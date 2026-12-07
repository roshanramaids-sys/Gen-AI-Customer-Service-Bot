"""Transactional SQLite ticket/agent store and runtime-reloadable SLA/routing settings."""

from __future__ import annotations

import copy
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import AppConfig
from src.security import SensitiveDataMasker


def default_ticket_settings(config: AppConfig) -> Dict[str, Any]:
    """Build default runtime settings from AppConfig."""
    return {
        "policy_version": 1,
        "timezone": config.sla_timezone,
        "business_hours_start": config.business_hours_start,
        "business_hours_end": config.business_hours_end,
        "working_days": [0, 1, 2, 3, 4],  # Monday-Friday
        "weekend_days": [5, 6],  # Saturday-Sunday
        "holidays": [],  # ISO dates: ["2026-12-25"]
        "sla_warning_percent": config.sla_warning_percent,
        "escalation_levels": ["agent", "team_lead", "support_manager"],
        "fallback_team": "general_support_queue",
        "duplicate_similarity_threshold": config.duplicate_similarity_threshold,
        "sla_policies": {
            "Critical": {"response_minutes": 15, "resolution_minutes": 120},
            "High": {"response_minutes": 30, "resolution_minutes": 240},
            "Medium": {"response_minutes": 120, "resolution_minutes": 480},
            "Low": {"response_minutes": 240, "resolution_minutes": 960},
            "category_overrides": {
                "billing": {
                    "Critical": {"response_minutes": 15, "resolution_minutes": 90},
                    "High": {"response_minutes": 30, "resolution_minutes": 180},
                },
                "damaged_product": {
                    "High": {"response_minutes": 30, "resolution_minutes": 240},
                },
            },
        },
        "priority_weights": {
            "severity": 0.40,
            "customer_impact": 0.25,
            "sentiment_urgency": 0.10,
            "waiting_time": 0.10,
            "sla_remaining": 0.05,
            "business_impact": 0.10,
        },
        "priority_thresholds": {
            "Critical": 70.0,
            "High": 50.0,
            "Medium": 25.0,
            "Low": 0.0,
        },
    }


class TicketSettingsManager:
    """Loads and persists runtime-modifiable SLA, calendar, priority, and routing settings."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self._lock = threading.Lock()
        if not self.settings_path.exists():
            self.save_settings(default_ticket_settings(self.config), bump_version=False)

    @property
    def settings_path(self) -> Path:
        return self.config.ticket_settings_path

    def get_settings(self) -> Dict[str, Any]:
        with self._lock:
            if not self.settings_path.exists():
                data = default_ticket_settings(self.config)
                self._write_atomic(data)
                return copy.deepcopy(data)
            try:
                loaded = json.loads(self.settings_path.read_text(encoding="utf-8"))
                base = default_ticket_settings(self.config)
                base.update(loaded)
                return base
            except Exception:
                return default_ticket_settings(self.config)

    def _write_atomic(self, payload: Dict[str, Any]) -> None:
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.settings_path)

    def save_settings(self, new_settings: Dict[str, Any], bump_version: bool = True) -> Dict[str, Any]:
        with self._lock:
            merged = default_ticket_settings(self.config)
            if self.settings_path.exists():
                try:
                    merged.update(json.loads(self.settings_path.read_text(encoding="utf-8")))
                except Exception:
                    pass
            current_ver = int(merged.get("policy_version", 1))
            merged.update(new_settings)
            if bump_version:
                merged["policy_version"] = current_ver + 1
            self._write_atomic(merged)
            return copy.deepcopy(merged)

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        current = self.get_settings()
        for key, val in patch.items():
            if isinstance(val, dict) and isinstance(current.get(key), dict):
                current[key] = {**current[key], **val}
            else:
                current[key] = val
        return self.save_settings(current, bump_version=True)


DEFAULT_AGENTS: List[Dict[str, Any]] = [
    {
        "agent_id": "agent_billing_1",
        "name": "Maya Lin",
        "team": "billing_team",
        "skills": ["billing", "refunds", "invoices", "payments"],
        "categories": ["billing", "refund", "payment"],
        "products": ["bootcamp", "course", "subscription"],
        "available": True,
        "max_workload": 5,
        "current_workload": 0,
        "schedule_start": "09:00",
        "schedule_end": "17:00",
        "timezone": "UTC",
    },
    {
        "agent_id": "agent_logistics_1",
        "name": "Carlos Rivera",
        "team": "logistics_team",
        "skills": ["delivery", "shipping", "tracking", "damaged_product"],
        "categories": ["delivery_delay", "damaged_product", "shipping"],
        "products": ["hardware", "kit", "merchandise"],
        "available": True,
        "max_workload": 5,
        "current_workload": 0,
        "schedule_start": "09:00",
        "schedule_end": "17:00",
        "timezone": "UTC",
    },
    {
        "agent_id": "agent_tech_1",
        "name": "Priya Nair",
        "team": "technical_support",
        "skills": ["technical", "access", "errors", "power_bi", "python"],
        "categories": ["technical_issue", "account_access", "course_content"],
        "products": ["bootcamp", "power_bi", "python", "data_science"],
        "available": True,
        "max_workload": 5,
        "current_workload": 0,
        "schedule_start": "09:00",
        "schedule_end": "17:00",
        "timezone": "UTC",
    },
]


class TicketStore:
    """Thread-safe, transactional SQLite store for tickets, agents, drafts, and audit logs."""

    JSON_FIELDS = {
        "evidence_refs",
        "extracted_evidence",
        "provenance",
        "missing_fields",
        "conflicting_fields",
        "priority_factors",
        "escalation_history",
        "related_tickets",
        "handoff_summary",
    }

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self.db_path = self.config.ticket_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._masker = SensitiveDataMasker(
            enabled=self.config.mask_sensitive_data,
            custom_patterns=self.config.custom_mask_patterns,
        )
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE,
                    customer_name TEXT,
                    customer_id TEXT,
                    customer_contact TEXT,
                    order_id TEXT,
                    invoice_number TEXT,
                    product_name TEXT,
                    product_id TEXT,
                    category TEXT NOT NULL,
                    subcategory TEXT,
                    description TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    customer_impact TEXT NOT NULL,
                    sentiment TEXT NOT NULL,
                    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
                    extracted_evidence_json TEXT NOT NULL DEFAULT '{}',
                    provenance_json TEXT NOT NULL DEFAULT '{}',
                    missing_fields_json TEXT NOT NULL DEFAULT '[]',
                    conflicting_fields_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    priority_score REAL NOT NULL,
                    priority_factors_json TEXT NOT NULL DEFAULT '{}',
                    priority_reason TEXT NOT NULL,
                    assigned_team TEXT,
                    assigned_agent TEXT,
                    routing_reason TEXT,
                    sla_policy_version INTEGER NOT NULL DEFAULT 1,
                    sla_response_minutes INTEGER NOT NULL,
                    sla_resolution_minutes INTEGER NOT NULL,
                    sla_response_deadline TEXT,
                    sla_deadline TEXT,
                    sla_original_deadline TEXT,
                    sla_warning_sent INTEGER NOT NULL DEFAULT 0,
                    sla_warning_at TEXT,
                    sla_breached INTEGER NOT NULL DEFAULT 0,
                    sla_breached_at TEXT,
                    escalation_level TEXT NOT NULL DEFAULT 'agent',
                    escalation_history_json TEXT NOT NULL DEFAULT '[]',
                    linked_ticket_id TEXT,
                    parent_ticket_id TEXT,
                    related_tickets_json TEXT NOT NULL DEFAULT '[]',
                    grouping_reason TEXT,
                    handoff_summary_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    assigned_at TEXT,
                    first_response_at TEXT,
                    resolved_at TEXT
                );

                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    team TEXT NOT NULL,
                    skills_json TEXT NOT NULL DEFAULT '[]',
                    categories_json TEXT NOT NULL DEFAULT '[]',
                    products_json TEXT NOT NULL DEFAULT '[]',
                    available INTEGER NOT NULL DEFAULT 1,
                    max_workload INTEGER NOT NULL DEFAULT 5,
                    current_workload INTEGER NOT NULL DEFAULT 0,
                    schedule_start TEXT NOT NULL DEFAULT '09:00',
                    schedule_end TEXT NOT NULL DEFAULT '17:00',
                    timezone TEXT NOT NULL DEFAULT 'UTC'
                );

                CREATE TABLE IF NOT EXISTS conversation_drafts (
                    conversation_id TEXT PRIMARY KEY,
                    draft_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ticket_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    ticket_id TEXT,
                    details_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS escalations (
                    escalation_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    ticket_id TEXT,
                    idempotency_key TEXT UNIQUE,
                    reason TEXT NOT NULL,
                    activated_condition TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    conversation_summary TEXT NOT NULL,
                    evidence_refs_json TEXT NOT NULL DEFAULT '[]',
                    sentiment_label TEXT,
                    emotion_labels_json TEXT NOT NULL DEFAULT '[]',
                    confidence REAL,
                    assigned_queue TEXT NOT NULL,
                    scheduled_for TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );

                CREATE TABLE IF NOT EXISTS conversation_sentiment_state (
                    conversation_id TEXT PRIMARY KEY,
                    history_json TEXT NOT NULL DEFAULT '[]',
                    negative_streak INTEGER NOT NULL DEFAULT 0,
                    first_unresolved_negative_at TEXT,
                    resolved INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversation_sessions (
                    session_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    auth_subject TEXT NOT NULL,
                    messages_json TEXT NOT NULL DEFAULT '[]',
                    summary TEXT NOT NULL DEFAULT '',
                    entities_json TEXT NOT NULL DEFAULT '{}',
                    superseded_entities_json TEXT NOT NULL DEFAULT '[]',
                    detected_languages_json TEXT NOT NULL DEFAULT '[]',
                    active_language TEXT NOT NULL DEFAULT 'en',
                    pending_intents_json TEXT NOT NULL DEFAULT '[]',
                    awaiting_clarification INTEGER NOT NULL DEFAULT 0,
                    clarification_reason TEXT,
                    last_activity_at TEXT NOT NULL,
                    session_expires_at TEXT NOT NULL,
                    summary_expires_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            cur = self._conn.execute("SELECT COUNT(*) AS cnt FROM agents")
            if cur.fetchone()["cnt"] == 0:
                for ag in DEFAULT_AGENTS:
                    self._upsert_agent_unlocked(ag)

    def _row_to_ticket(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for field in self.JSON_FIELDS:
            raw = d.pop(f"{field}_json", "{}")
            try:
                d[field] = json.loads(raw)
            except Exception:
                d[field] = [] if field in {"evidence_refs", "missing_fields", "conflicting_fields", "escalation_history", "related_tickets"} else {}
        d["sla_warning_sent"] = bool(d.get("sla_warning_sent", 0))
        d["sla_breached"] = bool(d.get("sla_breached", 0))
        return d

    def _upsert_agent_unlocked(self, agent: Dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT INTO agents (
                agent_id, name, team, skills_json, categories_json, products_json,
                available, max_workload, current_workload, schedule_start, schedule_end, timezone
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(agent_id) DO UPDATE SET
                name=excluded.name,
                team=excluded.team,
                skills_json=excluded.skills_json,
                categories_json=excluded.categories_json,
                products_json=excluded.products_json,
                available=excluded.available,
                max_workload=excluded.max_workload,
                current_workload=excluded.current_workload,
                schedule_start=excluded.schedule_start,
                schedule_end=excluded.schedule_end,
                timezone=excluded.timezone
            """,
            (
                agent["agent_id"],
                agent["name"],
                agent["team"],
                json.dumps(agent.get("skills", [])),
                json.dumps(agent.get("categories", [])),
                json.dumps(agent.get("products", [])),
                1 if agent.get("available", True) else 0,
                int(agent.get("max_workload", 5)),
                int(agent.get("current_workload", 0)),
                agent.get("schedule_start", "09:00"),
                agent.get("schedule_end", "17:00"),
                agent.get("timezone", "UTC"),
            ),
        )

    def upsert_agent(self, agent: Dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._upsert_agent_unlocked(agent)

    def list_agents(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM agents ORDER BY agent_id").fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                out.append(
                    {
                        "agent_id": d["agent_id"],
                        "name": d["name"],
                        "team": d["team"],
                        "skills": json.loads(d["skills_json"]),
                        "categories": json.loads(d["categories_json"]),
                        "products": json.loads(d["products_json"]),
                        "available": bool(d["available"]),
                        "max_workload": int(d["max_workload"]),
                        "current_workload": int(d["current_workload"]),
                        "schedule_start": d["schedule_start"],
                        "schedule_end": d["schedule_end"],
                        "timezone": d["timezone"],
                    }
                )
            return out

    def save_conversation_session(self, sess: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO conversation_sessions (
                    session_id, customer_id, auth_subject, messages_json, summary,
                    entities_json, superseded_entities_json, detected_languages_json,
                    active_language, pending_intents_json, awaiting_clarification,
                    clarification_reason, last_activity_at, session_expires_at,
                    summary_expires_at, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    messages_json=excluded.messages_json,
                    summary=excluded.summary,
                    entities_json=excluded.entities_json,
                    superseded_entities_json=excluded.superseded_entities_json,
                    detected_languages_json=excluded.detected_languages_json,
                    active_language=excluded.active_language,
                    pending_intents_json=excluded.pending_intents_json,
                    awaiting_clarification=excluded.awaiting_clarification,
                    clarification_reason=excluded.clarification_reason,
                    last_activity_at=excluded.last_activity_at,
                    session_expires_at=excluded.session_expires_at,
                    summary_expires_at=excluded.summary_expires_at,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (
                    sess["session_id"],
                    sess["customer_id"],
                    sess["auth_subject"],
                    json.dumps(sess.get("messages", [])),
                    self._masker.mask_text(sess.get("summary", "")),
                    json.dumps(sess.get("entities", {})),
                    json.dumps(sess.get("superseded_entities", [])),
                    json.dumps(sess.get("detected_languages", [])),
                    sess.get("active_language", "en"),
                    json.dumps(sess.get("pending_intents", [])),
                    1 if sess.get("awaiting_clarification") else 0,
                    sess.get("clarification_reason"),
                    sess["last_activity_at"],
                    sess["session_expires_at"],
                    sess["summary_expires_at"],
                    sess.get("status", "active"),
                    sess["created_at"],
                    sess["updated_at"],
                ),
            )
        return self.get_conversation_session(sess["session_id"])  # type: ignore[return-value]

    def get_conversation_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversation_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return self._row_to_session(row) if row else None

    def get_latest_session_for_customer(self, auth_subject: str, customer_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversation_sessions WHERE auth_subject = ? AND customer_id = ? ORDER BY last_activity_at DESC LIMIT 1",
                (auth_subject, customer_id),
            ).fetchone()
            return self._row_to_session(row) if row else None

    def _row_to_session(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["messages"] = json.loads(d.pop("messages_json", "[]"))
        d["entities"] = json.loads(d.pop("entities_json", "{}"))
        d["superseded_entities"] = json.loads(d.pop("superseded_entities_json", "[]"))
        d["detected_languages"] = json.loads(d.pop("detected_languages_json", "[]"))
        d["pending_intents"] = json.loads(d.pop("pending_intents_json", "[]"))
        d["awaiting_clarification"] = bool(d["awaiting_clarification"])
        return d

    def get_agent(self, agent_id: str) -> Optional[Dict[str, Any]]:
        for ag in self.list_agents():
            if ag["agent_id"] == agent_id:
                return ag
        return None

    def increment_agent_workload(self, agent_id: str, delta: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE agents SET current_workload = MAX(0, current_workload + ?) WHERE agent_id = ?",
                (delta, agent_id),
            )

    def save_ticket(self, ticket: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO tickets (
                    ticket_id, conversation_id, idempotency_key, customer_name, customer_id,
                    customer_contact, order_id, invoice_number, product_name, product_id,
                    category, subcategory, description, severity, customer_impact, sentiment,
                    evidence_refs_json, extracted_evidence_json, provenance_json,
                    missing_fields_json, conflicting_fields_json,
                    status, priority, priority_score, priority_factors_json, priority_reason,
                    assigned_team, assigned_agent, routing_reason,
                    sla_policy_version, sla_response_minutes, sla_resolution_minutes,
                    sla_response_deadline, sla_deadline, sla_original_deadline,
                    sla_warning_sent, sla_warning_at, sla_breached, sla_breached_at,
                    escalation_level, escalation_history_json,
                    linked_ticket_id, parent_ticket_id, related_tickets_json, grouping_reason,
                    handoff_summary_json, created_at, updated_at, assigned_at, first_response_at, resolved_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(ticket_id) DO UPDATE SET
                    status=excluded.status,
                    priority=excluded.priority,
                    priority_score=excluded.priority_score,
                    priority_factors_json=excluded.priority_factors_json,
                    priority_reason=excluded.priority_reason,
                    assigned_team=excluded.assigned_team,
                    assigned_agent=excluded.assigned_agent,
                    routing_reason=excluded.routing_reason,
                    evidence_refs_json=excluded.evidence_refs_json,
                    extracted_evidence_json=excluded.extracted_evidence_json,
                    provenance_json=excluded.provenance_json,
                    missing_fields_json=excluded.missing_fields_json,
                    conflicting_fields_json=excluded.conflicting_fields_json,
                    description=excluded.description,
                    sla_policy_version=excluded.sla_policy_version,
                    sla_response_minutes=excluded.sla_response_minutes,
                    sla_resolution_minutes=excluded.sla_resolution_minutes,
                    sla_response_deadline=excluded.sla_response_deadline,
                    sla_deadline=excluded.sla_deadline,
                    sla_warning_sent=excluded.sla_warning_sent,
                    sla_warning_at=excluded.sla_warning_at,
                    sla_breached=excluded.sla_breached,
                    sla_breached_at=excluded.sla_breached_at,
                    escalation_level=excluded.escalation_level,
                    escalation_history_json=excluded.escalation_history_json,
                    linked_ticket_id=excluded.linked_ticket_id,
                    parent_ticket_id=excluded.parent_ticket_id,
                    related_tickets_json=excluded.related_tickets_json,
                    grouping_reason=excluded.grouping_reason,
                    handoff_summary_json=excluded.handoff_summary_json,
                    updated_at=excluded.updated_at,
                    assigned_at=excluded.assigned_at,
                    first_response_at=excluded.first_response_at,
                    resolved_at=excluded.resolved_at
                """,
                (
                    ticket["ticket_id"],
                    ticket["conversation_id"],
                    ticket.get("idempotency_key"),
                    ticket.get("customer_name"),
                    ticket.get("customer_id"),
                    ticket.get("customer_contact"),
                    ticket.get("order_id"),
                    ticket.get("invoice_number"),
                    ticket.get("product_name"),
                    ticket.get("product_id"),
                    ticket["category"],
                    ticket.get("subcategory"),
                    ticket["description"],
                    ticket["severity"],
                    ticket["customer_impact"],
                    ticket["sentiment"],
                    json.dumps(ticket.get("evidence_refs", [])),
                    json.dumps(ticket.get("extracted_evidence", {})),
                    json.dumps(ticket.get("provenance", {})),
                    json.dumps(ticket.get("missing_fields", [])),
                    json.dumps(ticket.get("conflicting_fields", [])),
                    ticket["status"],
                    ticket["priority"],
                    float(ticket["priority_score"]),
                    json.dumps(ticket.get("priority_factors", {})),
                    ticket["priority_reason"],
                    ticket.get("assigned_team"),
                    ticket.get("assigned_agent"),
                    ticket.get("routing_reason"),
                    int(ticket.get("sla_policy_version", 1)),
                    int(ticket["sla_response_minutes"]),
                    int(ticket["sla_resolution_minutes"]),
                    ticket.get("sla_response_deadline"),
                    ticket.get("sla_deadline"),
                    ticket.get("sla_original_deadline"),
                    1 if ticket.get("sla_warning_sent") else 0,
                    ticket.get("sla_warning_at"),
                    1 if ticket.get("sla_breached") else 0,
                    ticket.get("sla_breached_at"),
                    ticket.get("escalation_level", "agent"),
                    json.dumps(ticket.get("escalation_history", [])),
                    ticket.get("linked_ticket_id"),
                    ticket.get("parent_ticket_id"),
                    json.dumps(ticket.get("related_tickets", [])),
                    ticket.get("grouping_reason"),
                    json.dumps(ticket.get("handoff_summary", {})),
                    ticket["created_at"],
                    ticket["updated_at"],
                    ticket.get("assigned_at"),
                    ticket.get("first_response_at"),
                    ticket.get("resolved_at"),
                ),
            )
        return self.get_ticket(ticket["ticket_id"])  # type: ignore[return-value]

    def get_ticket(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
            return self._row_to_ticket(row) if row else None

    def get_by_idempotency_key(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tickets WHERE idempotency_key = ?", (key,)).fetchone()
            return self._row_to_ticket(row) if row else None

    def list_tickets(
        self,
        status: Optional[str] = None,
        priority: Optional[str] = None,
        team: Optional[str] = None,
        agent: Optional[str] = None,
        unresolved_only: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if priority:
            clauses.append("priority = ?")
            params.append(priority)
        if team:
            clauses.append("assigned_team = ?")
            params.append(team)
        if agent:
            clauses.append("assigned_agent = ?")
            params.append(agent)
        if unresolved_only:
            clauses.append("status NOT IN ('resolved', 'closed')")

        sql = "SELECT * FROM tickets"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC"

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_ticket(r) for r in rows]

    def save_conversation_draft(self, conversation_id: str, draft: Dict[str, Any]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO conversation_drafts (conversation_id, draft_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    draft_json=excluded.draft_json,
                    updated_at=excluded.updated_at
                """,
                (conversation_id, json.dumps(draft), now_iso),
            )

    def get_conversation_draft(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT draft_json FROM conversation_drafts WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return json.loads(row["draft_json"]) if row else None

    def delete_conversation_draft(self, conversation_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM conversation_drafts WHERE conversation_id = ?",
                (conversation_id,),
            )

    def record_audit(
        self,
        actor: str,
        action: str,
        ticket_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        now: Optional[datetime] = None,
    ) -> None:
        ts = (now or datetime.now(timezone.utc)).isoformat()
        safe_details = self._masker.mask_dict(details or {})
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO ticket_audit_log (timestamp, actor, action, ticket_id, details_json) VALUES (?, ?, ?, ?, ?)",
                (ts, self._masker.mask_text(actor), action, ticket_id, json.dumps(safe_details)),
            )

    def list_audit_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM ticket_audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "actor": r["actor"],
                    "action": r["action"],
                    "ticket_id": r["ticket_id"],
                    "details": json.loads(r["details_json"]),
                }
                for r in rows
            ]

    def save_escalation(self, esc: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO escalations (
                    escalation_id, conversation_id, ticket_id, idempotency_key,
                    reason, activated_condition, severity, priority, timestamp,
                    conversation_summary, evidence_refs_json, sentiment_label,
                    emotion_labels_json, confidence, assigned_queue, scheduled_for,
                    status, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(escalation_id) DO UPDATE SET
                    status=excluded.status,
                    assigned_queue=excluded.assigned_queue,
                    scheduled_for=excluded.scheduled_for,
                    resolved_at=excluded.resolved_at
                """,
                (
                    esc["escalation_id"],
                    esc["conversation_id"],
                    esc.get("ticket_id"),
                    esc.get("idempotency_key"),
                    self._masker.mask_text(esc["reason"]),
                    esc["activated_condition"],
                    esc["severity"],
                    esc["priority"],
                    esc["timestamp"],
                    self._masker.mask_text(esc["conversation_summary"]),
                    json.dumps(esc.get("evidence_refs", [])),
                    esc.get("sentiment_label"),
                    json.dumps(esc.get("emotion_labels", [])),
                    esc.get("confidence"),
                    esc["assigned_queue"],
                    esc.get("scheduled_for"),
                    esc["status"],
                    esc["created_at"],
                    esc.get("resolved_at"),
                ),
            )
        return self.get_escalation(esc["escalation_id"])  # type: ignore[return-value]

    def get_escalation(self, escalation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM escalations WHERE escalation_id = ?",
                (escalation_id,),
            ).fetchone()
            return self._row_to_escalation(row) if row else None

    def get_escalation_by_idempotency_key(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM escalations WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
            return self._row_to_escalation(row) if row else None

    def list_escalations(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM escalations"
        params: List[Any] = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY created_at DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_escalation(r) for r in rows]

    def _row_to_escalation(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["evidence_refs"] = json.loads(d.pop("evidence_refs_json", "[]"))
        d["emotion_labels"] = json.loads(d.pop("emotion_labels_json", "[]"))
        return d

    def get_conversation_sentiment_state(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversation_sentiment_state WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["history"] = json.loads(d.pop("history_json", "[]"))
            d["resolved"] = bool(d["resolved"])
            return d

    def save_conversation_sentiment_state(self, state: Dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO conversation_sentiment_state (
                    conversation_id, history_json, negative_streak,
                    first_unresolved_negative_at, resolved, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    history_json=excluded.history_json,
                    negative_streak=excluded.negative_streak,
                    first_unresolved_negative_at=excluded.first_unresolved_negative_at,
                    resolved=excluded.resolved,
                    updated_at=excluded.updated_at
                """,
                (
                    state["conversation_id"],
                    json.dumps(state.get("history", [])),
                    int(state.get("negative_streak", 0)),
                    state.get("first_unresolved_negative_at"),
                    1 if state.get("resolved") else 0,
                    state["updated_at"],
                ),
            )

    def list_unresolved_negative_conversations(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM conversation_sentiment_state WHERE resolved = 0 AND first_unresolved_negative_at IS NOT NULL"
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["history"] = json.loads(d.pop("history_json", "[]"))
                d["resolved"] = False
                out.append(d)
            return out

    def save_conversation_session(self, sess: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO conversation_sessions (
                    session_id, customer_id, auth_subject, messages_json, summary,
                    entities_json, superseded_entities_json, detected_languages_json,
                    active_language, pending_intents_json, awaiting_clarification,
                    clarification_reason, last_activity_at, session_expires_at,
                    summary_expires_at, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    messages_json=excluded.messages_json,
                    summary=excluded.summary,
                    entities_json=excluded.entities_json,
                    superseded_entities_json=excluded.superseded_entities_json,
                    detected_languages_json=excluded.detected_languages_json,
                    active_language=excluded.active_language,
                    pending_intents_json=excluded.pending_intents_json,
                    awaiting_clarification=excluded.awaiting_clarification,
                    clarification_reason=excluded.clarification_reason,
                    last_activity_at=excluded.last_activity_at,
                    session_expires_at=excluded.session_expires_at,
                    summary_expires_at=excluded.summary_expires_at,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (
                    sess["session_id"],
                    sess["customer_id"],
                    sess["auth_subject"],
                    json.dumps(sess.get("messages", [])),
                    self._masker.mask_text(sess.get("summary", "")),
                    json.dumps(sess.get("entities", {})),
                    json.dumps(sess.get("superseded_entities", [])),
                    json.dumps(sess.get("detected_languages", [])),
                    sess.get("active_language", "en"),
                    json.dumps(sess.get("pending_intents", [])),
                    1 if sess.get("awaiting_clarification") else 0,
                    sess.get("clarification_reason"),
                    sess["last_activity_at"],
                    sess["session_expires_at"],
                    sess["summary_expires_at"],
                    sess.get("status", "active"),
                    sess["created_at"],
                    sess["updated_at"],
                ),
            )
        return self.get_conversation_session(sess["session_id"])  # type: ignore[return-value]

    def get_conversation_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversation_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return self._row_to_session(row) if row else None

    def get_latest_session_for_customer(self, auth_subject: str, customer_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversation_sessions WHERE auth_subject = ? AND customer_id = ? ORDER BY last_activity_at DESC LIMIT 1",
                (auth_subject, customer_id),
            ).fetchone()
            return self._row_to_session(row) if row else None

    def _row_to_session(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["messages"] = json.loads(d.pop("messages_json", "[]"))
        d["entities"] = json.loads(d.pop("entities_json", "{}"))
        d["superseded_entities"] = json.loads(d.pop("superseded_entities_json", "[]"))
        d["detected_languages"] = json.loads(d.pop("detected_languages_json", "[]"))
        d["pending_intents"] = json.loads(d.pop("pending_intents_json", "[]"))
        d["awaiting_clarification"] = bool(d["awaiting_clarification"])
        return d
