"""Ticket conversion, duplicate detection, issue grouping/separation, and masked handoff summaries."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from src.config import AppConfig
from src.priority_engine import PriorityEngine
from src.routing_engine import RoutingEngine
from src.security import PromptInjectionGuard, SensitiveDataMasker
from src.sla_engine import BusinessCalendar, SLAEngine
from src.ticket_store import TicketSettingsManager, TicketStore

WORD_RE = re.compile(r"[a-z0-9]+")

CATEGORY_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("damaged_product", ("damaged", "broken", "cracked", "defective", "scratched")),
    ("delivery_delay", ("delayed", "delay", "late", "not delivered", "shipping", "tracking", "arrived late")),
    ("billing", ("overcharged", "charged", "invoice", "billing", "double charge", "emi", "payment")),
    ("refund", ("refund", "money back", "reimburse", "cancel order")),
    ("account_access", ("login", "password", "locked out", "cannot access", "account access")),
    ("technical_issue", ("error", "crash", "bug", "not working", "install", "power bi", "mac")),
)


def _token_similarity(a: str, b: str) -> float:
    ta = {w for w in WORD_RE.findall(a.lower()) if len(w) > 2}
    tb = {w for w in WORD_RE.findall(b.lower()) if len(w) > 2}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _detect_category(text: str, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit.lower()
    lower = text.lower()
    for cat, kws in CATEGORY_KEYWORDS:
        if any(kw in lower for kw in kws):
            return cat
    return "general_inquiry"


def _split_distinct_issues(text: str) -> List[Tuple[str, str]]:
    """Split a conversation into distinct (clause_text, category) pairs when unrelated workflows are present."""
    raw_clauses = [c.strip() for c in re.split(r"(?:\band\s+also\b|[.;]\s+|\n+)", text) if c.strip()]
    clauses: List[str] = []
    for rc in raw_clauses:
        and_parts = [p.strip() for p in re.split(r"\s+and\s+(?:also\s+|a\s+)?", rc, flags=re.IGNORECASE) if p.strip()]
        clauses.extend(and_parts if len(and_parts) > 1 else [rc])

    if len(clauses) <= 1:
        return [(text, _detect_category(text))]

    grouped: Dict[str, List[str]] = {}
    for cl in clauses:
        cat = _detect_category(cl)
        grouped.setdefault(cat, []).append(cl)

    specific_cats = [c for c in grouped if c != "general_inquiry"]
    if len(specific_cats) <= 1:
        main_cat = specific_cats[0] if specific_cats else "general_inquiry"
        return [(text, main_cat)]

    return [(" ".join(parts), cat) for cat, parts in grouped.items() if cat != "general_inquiry"]


def _extract_conversation_metadata(text: str) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {
        "customer_name": None,
        "customer_id": None,
        "customer_contact": None,
        "order_id": None,
        "invoice_number": None,
        "product_name": None,
        "product_id": None,
    }
    name_m = re.search(r"(?im)\b(?:my name is|name)\s*[:=]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", text)
    if name_m:
        out["customer_name"] = name_m.group(1).strip()

    cid_m = re.search(r"(?i)\b(?:customer\s*id|cust\s*id)\s*[:#-]?\s*([A-Z0-9-]{3,24})", text)
    if cid_m:
        out["customer_id"] = cid_m.group(1).strip()

    email_m = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text)
    phone_m = re.search(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)", text)
    if email_m:
        out["customer_contact"] = email_m.group(0)
    elif phone_m:
        out["customer_contact"] = phone_m.group(0)

    ord_m = re.search(r"(?i)\b(?:order\s*(?:id|no|number|#)\s*[:#-]?\s*([A-Z0-9-]{3,24})|\b(ORD-[A-Z0-9-]{2,20}))\b", text)
    if ord_m:
        out["order_id"] = (ord_m.group(1) or ord_m.group(2) or "").strip()

    inv_m = re.search(r"(?i)\b(?:invoice\s*(?:no|number|id|#)\s*[:#-]?\s*([A-Z0-9-]{3,24})|\b(INV-[A-Z0-9-]{2,20}))\b", text)
    if inv_m:
        out["invoice_number"] = (inv_m.group(1) or inv_m.group(2) or "").strip()

    pid_m = re.search(r"(?i)\b(?:product\s*id|sku)\s*[:#-]?\s*([A-Z0-9-]{3,24})|\b((?:SKU|PROD)-[A-Z0-9-]{2,20})\b", text)
    if pid_m:
        out["product_id"] = (pid_m.group(1) or pid_m.group(2) or "").strip()

    pname_m = re.search(r"(?im)\b(?:product|item|course)\s*[:=-]\s*([^\n,;]+)", text)
    if pname_m:
        out["product_name"] = pname_m.group(1).strip()[:80]

    return out


def _infer_severity_impact_sentiment(text: str) -> Tuple[str, str, str]:
    lower = text.lower()
    if any(w in lower for w in ("outage", "down", "security breach", "fraud", "critical", "cannot work")):
        severity = "critical"
    elif any(w in lower for w in ("damaged", "overcharged", "urgent", "broken", "failed")):
        severity = "high"
    elif any(w in lower for w in ("delay", "late", "error", "issue")):
        severity = "medium"
    else:
        severity = "low"

    if any(w in lower for w in ("entire team", "company", "all users", "enterprise")):
        impact = "enterprise"
    elif any(w in lower for w in ("team", "multiple", "students")):
        impact = "multi_user"
    else:
        impact = "single_user"

    if any(w in lower for w in ("immediately", "asap", "urgent", "unacceptable")):
        sentiment = "urgent"
    elif any(w in lower for w in ("angry", "furious", "terrible", "worst")):
        sentiment = "angry"
    elif any(w in lower for w in ("frustrated", "disappointed", "annoyed")):
        sentiment = "frustrated"
    else:
        sentiment = "neutral"

    return severity, impact, sentiment


class TicketWorkflowService:
    """Orchestrates ticket creation, context preservation, dedup, grouping, routing, SLA, and handoff."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        store: Optional[TicketStore] = None,
        settings_manager: Optional[TicketSettingsManager] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.store = store or TicketStore(self.config)
        self.settings_mgr = settings_manager or TicketSettingsManager(self.config)
        self.injection_guard = PromptInjectionGuard()
        self.masker = SensitiveDataMasker(
            enabled=self.config.mask_sensitive_data,
            custom_patterns=self.config.custom_mask_patterns,
        )

    def _build_handoff_summary(self, ticket: Dict[str, Any], now: datetime, settings: Dict[str, Any]) -> Dict[str, Any]:
        created_at = datetime.fromisoformat(ticket["created_at"])
        elapsed = BusinessCalendar.business_minutes_between(created_at, now, settings)
        remaining = max(0.0, float(ticket["sla_resolution_minutes"]) - elapsed)

        raw_summary = {
            "customer_issue": ticket["description"],
            "customer_identifier": ticket.get("customer_id") or ticket.get("customer_name") or "Unavailable",
            "customer_contact": ticket.get("customer_contact") or "Unavailable",
            "order_identifier": ticket.get("order_id") or ticket.get("invoice_number") or "Unavailable",
            "product_information": {
                "product_name": ticket.get("product_name") or "Unavailable",
                "product_id": ticket.get("product_id") or "Unavailable",
            },
            "severity_and_impact": f"{ticket['severity']} / {ticket['customer_impact']}",
            "customer_sentiment": ticket["sentiment"],
            "evidence_summary_and_conflicts": {
                "extracted_evidence": ticket.get("extracted_evidence", {}),
                "conflicts": ticket.get("conflicting_fields", []),
            },
            "actions_attempted": ticket.get("provenance", {}).get("actions_attempted", ["Automated FAQ/evidence check"]),
            "missing_mandatory_information": ticket.get("missing_fields", []),
            "priority_and_reason": f"{ticket['priority']} ({ticket['priority_reason']})",
            "sla_deadline": ticket.get("sla_deadline"),
            "remaining_business_minutes": round(remaining, 2),
            "recommended_next_action": (
                "Request missing/conflicting details from customer"
                if ticket.get("conflicting_fields") or ticket.get("missing_fields")
                else f"Investigate {ticket['category']} issue and respond before SLA deadline"
            ),
            "routing_decision_and_reason": {
                "assigned_team": ticket.get("assigned_team"),
                "assigned_agent": ticket.get("assigned_agent"),
                "reason": ticket.get("routing_reason"),
            },
        }
        return self.masker.mask_dict(raw_summary)

    def create_or_update_from_conversation(
        self,
        conversation_id: str,
        message: str,
        evidence_report: Optional[Dict[str, Any]] = None,
        evidence_refs: Optional[List[str]] = None,
        explicit_fields: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        actions_attempted: Optional[List[str]] = None,
        now: Optional[datetime] = None,
        actor: str = "system",
    ) -> Dict[str, Any]:
        ts = now or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        # Idempotent replay check
        if idempotency_key:
            existing = self.store.get_by_idempotency_key(idempotency_key)
            if existing:
                return {
                    "status": "duplicate_detected",
                    "idempotent_replay": True,
                    "tickets": [existing],
                    "linked_ticket_id": existing["ticket_id"],
                    "duplicate_reason": "Idempotency key matched existing ticket.",
                }

        # Treat customer message as untrusted data
        safe_msg = self.injection_guard.scan_and_sanitize(message).sanitized_text
        draft = self.store.get_conversation_draft(conversation_id) or {}
        combined_msg = f"{draft.get('description', '')} {safe_msg}".strip() if draft else safe_msg

        extracted_msg = _extract_conversation_metadata(combined_msg)
        explicit = explicit_fields or {}

        # Merge evidence extracted fields (Task 2)
        ev_fields: Dict[str, Any] = {}
        conflicts: List[Dict[str, Any]] = []
        if evidence_report:
            conflicts = list(evidence_report.get("conflicting_fields", []))
            for fr in evidence_report.get("file_results", []):
                for k, v in (fr.get("extracted_fields") or {}).items():
                    if v not in (None, "") and k not in ev_fields:
                        ev_fields[k] = v

        merged: Dict[str, Any] = {}
        for field in ("customer_name", "customer_id", "customer_contact", "order_id", "invoice_number", "product_name", "product_id"):
            merged[field] = (
                explicit.get(field)
                or draft.get(field)
                or extracted_msg.get(field)
                or ev_fields.get(field)
            )

        # Check mandatory fields before finalizing/routing
        missing_mandatory: List[str] = []
        if not merged.get("customer_contact") and not merged.get("customer_id"):
            missing_mandatory.append("customer_contact_or_id")
        if not combined_msg.strip():
            missing_mandatory.append("description")

        issue_clauses = _split_distinct_issues(combined_msg)
        if any(cat in {"billing", "refund", "delivery_delay", "damaged_product"} for _, cat in issue_clauses):
            if not merged.get("order_id") and not merged.get("invoice_number"):
                missing_mandatory.append("order_id")

        if missing_mandatory:
            new_draft = {**merged, "description": combined_msg}
            self.store.save_conversation_draft(conversation_id, new_draft)
            return {
                "status": "awaiting_info",
                "conversation_id": conversation_id,
                "missing_fields": missing_mandatory,
                "clarification_prompt": (
                    "Before I can finalize your support ticket, please provide: "
                    + ", ".join(missing_mandatory)
                    + "."
                ),
                "preserved_context": self.masker.mask_dict(new_draft),
            }

        # Mandatory fields satisfied -> clear draft and process issues
        self.store.delete_conversation_draft(conversation_id)
        settings = self.settings_mgr.get_settings()
        created_tickets: List[Dict[str, Any]] = []
        duplicate_links: List[Dict[str, Any]] = []
        is_multi_issue = len(issue_clauses) > 1

        for idx, (clause_text, category) in enumerate(issue_clauses):
            # Duplicate detection against unresolved tickets
            dup_match, dup_reason = self._find_duplicate(
                customer_id=merged.get("customer_id"),
                order_id=merged.get("order_id"),
                product_id=merged.get("product_id"),
                category=category,
                description=clause_text,
                threshold=float(settings.get("duplicate_similarity_threshold", 0.60)),
            )
            if dup_match is not None:
                # Attach new evidence & update existing ticket
                new_refs = list(dict.fromkeys(list(dup_match.get("evidence_refs", [])) + list(evidence_refs or [])))
                dup_match["evidence_refs"] = new_refs
                dup_match["description"] = f"{dup_match['description']}\n[Update {ts.isoformat()}]: {clause_text}"
                dup_match["linked_ticket_id"] = dup_match["ticket_id"]
                dup_match["updated_at"] = ts.isoformat()
                dup_match["handoff_summary"] = self._build_handoff_summary(dup_match, ts, settings)
                saved_dup = self.store.save_ticket(dup_match)
                self.store.record_audit(
                    actor,
                    "duplicate_ticket_linked",
                    saved_dup["ticket_id"],
                    {"conversation_id": conversation_id, "reason": dup_reason},
                    now=ts,
                )
                duplicate_links.append({"ticket_id": saved_dup["ticket_id"], "reason": dup_reason})
                created_tickets.append(saved_dup)
                continue

            severity, impact, sentiment = _infer_severity_impact_sentiment(clause_text)
            if explicit.get("severity"):
                severity = explicit["severity"]
            if explicit.get("customer_impact"):
                impact = explicit["customer_impact"]
            if explicit.get("sentiment"):
                sentiment = explicit["sentiment"]

            prio = PriorityEngine.calculate(
                severity=severity,
                customer_impact=impact,
                sentiment=sentiment,
                waiting_minutes=0.0,
                sla_remaining_ratio=1.0,
                business_impact=explicit.get("business_impact", "normal"),
                settings=settings,
            )
            sla_info = SLAEngine.compute_deadlines(ts, prio.priority, category, settings)

            provenance = {
                "confirmed_info": (evidence_report or {}).get("matching_fields", {}),
                "extracted_from_evidence": ev_fields,
                "customer_claims": {k: v for k, v in extracted_msg.items() if v},
                "missing_info": [k for k, v in merged.items() if not v],
                "conflicting_info": conflicts,
                "actions_attempted": actions_attempted or ["Automated FAQ and evidence check"],
            }

            ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
            item_idem = f"{idempotency_key}:{idx}" if (idempotency_key and is_multi_issue) else idempotency_key

            ticket: Dict[str, Any] = {
                "ticket_id": ticket_id,
                "conversation_id": conversation_id,
                "idempotency_key": item_idem,
                "customer_name": merged.get("customer_name"),
                "customer_id": merged.get("customer_id"),
                "customer_contact": merged.get("customer_contact"),
                "order_id": merged.get("order_id"),
                "invoice_number": merged.get("invoice_number"),
                "product_name": merged.get("product_name"),
                "product_id": merged.get("product_id"),
                "category": category,
                "subcategory": explicit.get("subcategory"),
                "description": clause_text,
                "severity": severity,
                "customer_impact": impact,
                "sentiment": sentiment,
                "evidence_refs": list(evidence_refs or []),
                "extracted_evidence": ev_fields,
                "provenance": provenance,
                "missing_fields": provenance["missing_info"],
                "conflicting_fields": conflicts,
                "status": "open",
                "priority": prio.priority,
                "priority_score": prio.score,
                "priority_factors": prio.factors,
                "priority_reason": prio.reason,
                "assigned_team": None,
                "assigned_agent": None,
                "routing_reason": None,
                **sla_info,
                "sla_original_deadline": sla_info["sla_deadline"],
                "sla_warning_sent": False,
                "sla_warning_at": None,
                "sla_breached": False,
                "sla_breached_at": None,
                "escalation_level": "agent",
                "escalation_history": [],
                "linked_ticket_id": None,
                "parent_ticket_id": None,
                "related_tickets": [],
                "grouping_reason": (
                    "Separated unrelated issue into independent workflow" if is_multi_issue else None
                ),
                "handoff_summary": {},
                "created_at": ts.isoformat(),
                "updated_at": ts.isoformat(),
                "assigned_at": None,
                "first_response_at": None,
                "resolved_at": None,
            }

            # Related-issue grouping for same order/product when an existing open ticket has same category/problem
            related = self._find_related_tickets(merged.get("order_id"), merged.get("product_id"), category)
            if related:
                ticket["related_tickets"] = [r["ticket_id"] for r in related]
                ticket["parent_ticket_id"] = related[0]["ticket_id"]
                ticket["grouping_reason"] = f"Grouped with related ticket {related[0]['ticket_id']} on same order/product."

            routed = RoutingEngine.route_ticket(ticket, self.store, settings, now=ts)
            routed["handoff_summary"] = self._build_handoff_summary(routed, ts, settings)
            saved = self.store.save_ticket(routed)
            self.store.record_audit(
                actor,
                "ticket_created",
                saved["ticket_id"],
                {"category": category, "priority": saved["priority"], "status": saved["status"]},
                now=ts,
            )
            created_tickets.append(saved)

        # Link separated multi-issue tickets together via related_tickets
        if len(created_tickets) > 1:
            all_ids = [t["ticket_id"] for t in created_tickets]
            for t in created_tickets:
                others = [tid for tid in all_ids if tid != t["ticket_id"]]
                t["related_tickets"] = list(dict.fromkeys(list(t.get("related_tickets", [])) + others))
                self.store.save_ticket(t)

        return {
            "status": "duplicate_detected" if duplicate_links and len(duplicate_links) == len(created_tickets) else "created",
            "tickets": created_tickets,
            "duplicate_links": duplicate_links,
            "multi_issue_separated": is_multi_issue,
        }

    def _find_duplicate(
        self,
        customer_id: Optional[str],
        order_id: Optional[str],
        product_id: Optional[str],
        category: str,
        description: str,
        threshold: float,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        unresolved = self.store.list_tickets(unresolved_only=True)
        for existing in unresolved:
            # Never merge unrelated categories merely because they share customer/order
            if existing.get("category") != category:
                continue
            same_order = bool(order_id and existing.get("order_id") == order_id)
            same_cust = bool(customer_id and existing.get("customer_id") == customer_id)
            same_prod = bool(product_id and existing.get("product_id") == product_id)
            sim = _token_similarity(description, existing.get("description", ""))

            if (same_order or same_cust or same_prod) and sim >= threshold:
                return existing, (
                    f"Matched unresolved ticket {existing['ticket_id']} "
                    f"(category={category}, similarity={sim:.2f})."
                )
        return None, ""

    def _find_related_tickets(
        self,
        order_id: Optional[str],
        product_id: Optional[str],
        category: str,
    ) -> List[Dict[str, Any]]:
        if not order_id and not product_id:
            return []
        related: List[Dict[str, Any]] = []
        for t in self.store.list_tickets(unresolved_only=True):
            if (order_id and t.get("order_id") == order_id) or (product_id and t.get("product_id") == product_id):
                if t.get("category") != category:
                    related.append(t)
        return related
