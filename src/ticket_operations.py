"""RBAC-protected ticket operations service and independent background SLA monitor."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.config import AppConfig
from src.escalation_engine import IntelligentEscalationEngine
from src.priority_engine import PriorityEngine
from src.routing_engine import RoutingEngine
from src.security import AccessControlManager
from src.sla_engine import SLAEngine
from src.ticket_service import TicketWorkflowService
from src.ticket_store import TicketSettingsManager, TicketStore


class SLAMonitorWorker:
    """Monitors open tickets for SLA warnings, breaches, runtime policy changes, and routing retries."""

    def __init__(
        self,
        store: TicketStore,
        settings_manager: TicketSettingsManager,
        escalation_engine: Optional[IntelligentEscalationEngine] = None,
    ) -> None:
        self.store = store
        self.settings_mgr = settings_manager
        self.escalation_engine = escalation_engine
        self._stop_event: Optional[threading.Event] = None
        self._thread: Optional[threading.Thread] = None

    def run_once(self, now: Optional[datetime] = None) -> Dict[str, Any]:
        ts = now or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        settings = self.settings_mgr.get_settings()
        active_ver = int(settings.get("policy_version", 1))
        open_tickets = self.store.list_tickets(unresolved_only=True)

        events: List[Dict[str, Any]] = []
        recalculated_count = 0

        for ticket in open_tickets:
            if int(ticket.get("sla_policy_version", 1)) != active_ver:
                updated, evs = SLAEngine.recalculate_ticket_for_policy(ticket, ts, settings)
                prio = PriorityEngine.recalculate_for_ticket(updated, ts, settings)
                updated["priority"] = prio.priority
                updated["priority_score"] = prio.score
                updated["priority_factors"] = prio.factors
                updated["priority_reason"] = prio.reason
                recalculated_count += 1
            else:
                updated, evs = SLAEngine.evaluate_ticket_sla(ticket, ts, settings)

            if evs or updated != ticket:
                self.store.save_ticket(updated)
                for ev in evs:
                    self.store.record_audit("sla_monitor", ev["type"], ticket["ticket_id"], ev, now=ts)
                events.extend(evs)

        retried = RoutingEngine.retry_pending_routing(self.store, settings, now=ts)
        neg_escalations = (
            self.escalation_engine.check_unresolved_negative_escalations(now=ts)
            if self.escalation_engine is not None
            else []
        )
        return {
            "checked_tickets": len(open_tickets),
            "recalculated_tickets": recalculated_count,
            "sla_events": events,
            "routing_retried": len(retried),
            "unresolved_negative_escalations": len(neg_escalations),
        }

    def start(self, poll_interval_seconds: float = 30.0) -> threading.Thread:
        self.stop()
        stop_ev = threading.Event()
        self._stop_event = stop_ev

        def _loop() -> None:
            while not stop_ev.is_set():
                try:
                    self.run_once()
                except Exception as exc:
                    self.store.record_audit("sla_monitor", "monitor_error", None, {"error": str(exc)})
                stop_ev.wait(timeout=max(0.02, poll_interval_seconds))

        t = threading.Thread(target=_loop, name="sla-monitor-worker", daemon=True)
        self._thread = t
        t.start()
        return t

    def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._stop_event = None
        self._thread = None


class TicketOperationsService:
    """Enforces RBAC on all ticket, routing, agent, and SLA configuration operations."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        access_control: Optional[AccessControlManager] = None,
        store: Optional[TicketStore] = None,
        settings_manager: Optional[TicketSettingsManager] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.access = access_control or AccessControlManager(secret_key=self.config.auth_secret_key)
        self.store = store or TicketStore(self.config)
        self.settings_mgr = settings_manager or TicketSettingsManager(self.config)
        self.workflow = TicketWorkflowService(self.config, self.store, self.settings_mgr)
        self.escalation_engine = IntelligentEscalationEngine(
            config=self.config,
            store=self.store,
            settings_manager=self.settings_mgr,
            access_control=self.access,
        )
        self.sla_monitor = SLAMonitorWorker(self.store, self.settings_mgr, escalation_engine=self.escalation_engine)

    def create_ticket_from_conversation(
        self,
        token: Optional[str],
        conversation_id: str,
        message: str,
        evidence_report: Optional[Dict[str, Any]] = None,
        evidence_refs: Optional[List[str]] = None,
        explicit_fields: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        now: Optional[datetime] = None,
        claimed_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = self.access.authorize(token, "create_ticket", claimed_role=claimed_role)
        return self.workflow.create_or_update_from_conversation(
            conversation_id=conversation_id,
            message=message,
            evidence_report=evidence_report,
            evidence_refs=evidence_refs,
            explicit_fields=explicit_fields,
            idempotency_key=idempotency_key,
            now=now,
            actor=session.username,
        )

    def list_tickets(
        self,
        token: Optional[str],
        status: Optional[str] = None,
        priority: Optional[str] = None,
        team: Optional[str] = None,
        agent: Optional[str] = None,
        claimed_role: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        self.access.authorize(token, "view_tickets", claimed_role=claimed_role)
        return self.store.list_tickets(status=status, priority=priority, team=team, agent=agent)

    def get_ticket(
        self,
        token: Optional[str],
        ticket_id: str,
        claimed_role: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        self.access.authorize(token, "view_tickets", claimed_role=claimed_role)
        return self.store.get_ticket(ticket_id)

    def assign_ticket(
        self,
        token: Optional[str],
        ticket_id: str,
        agent_id: str,
        now: Optional[datetime] = None,
        claimed_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = self.access.authorize(token, "assign_ticket", claimed_role=claimed_role)
        ts = now or datetime.now(timezone.utc)
        ticket = self.store.get_ticket(ticket_id)
        if not ticket:
            raise ValueError(f"Ticket '{ticket_id}' not found.")
        agent = self.store.get_agent(agent_id)
        if not agent:
            raise ValueError(f"Agent '{agent_id}' not found.")
        if not agent["available"] or agent["current_workload"] >= agent["max_workload"]:
            raise ValueError(f"Agent '{agent_id}' is unavailable or at workload capacity.")

        prev = ticket.get("assigned_agent")
        if prev and prev != agent_id:
            self.store.increment_agent_workload(prev, -1)
        if prev != agent_id:
            self.store.increment_agent_workload(agent_id, 1)

        ticket["assigned_agent"] = agent_id
        ticket["assigned_team"] = agent["team"]
        ticket["status"] = "assigned"
        ticket["assigned_at"] = ts.isoformat()
        ticket["updated_at"] = ts.isoformat()
        ticket["routing_reason"] = f"Manually assigned to {agent['name']} by {session.username}."
        saved = self.store.save_ticket(ticket)
        self.store.record_audit(session.username, "ticket_assigned", ticket_id, {"agent_id": agent_id}, now=ts)
        return saved

    def update_ticket_status(
        self,
        token: Optional[str],
        ticket_id: str,
        new_status: str,
        now: Optional[datetime] = None,
        claimed_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = self.access.authorize(token, "assign_ticket", claimed_role=claimed_role)
        ts = now or datetime.now(timezone.utc)
        ticket = self.store.get_ticket(ticket_id)
        if not ticket:
            raise ValueError(f"Ticket '{ticket_id}' not found.")

        old_status = ticket["status"]
        ticket["status"] = new_status
        ticket["updated_at"] = ts.isoformat()
        if new_status in {"resolved", "closed"} and old_status not in {"resolved", "closed"}:
            ticket["resolved_at"] = ts.isoformat()
            if ticket.get("assigned_agent"):
                self.store.increment_agent_workload(ticket["assigned_agent"], -1)
        saved = self.store.save_ticket(ticket)
        self.store.record_audit(
            session.username,
            "ticket_status_updated",
            ticket_id,
            {"from": old_status, "to": new_status},
            now=ts,
        )
        return saved

    def recalculate_priority(
        self,
        token: Optional[str],
        ticket_id: str,
        severity: Optional[str] = None,
        customer_impact: Optional[str] = None,
        business_impact: str = "normal",
        now: Optional[datetime] = None,
        claimed_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = self.access.authorize(token, "change_priority", claimed_role=claimed_role)
        ts = now or datetime.now(timezone.utc)
        ticket = self.store.get_ticket(ticket_id)
        if not ticket:
            raise ValueError(f"Ticket '{ticket_id}' not found.")
        if severity:
            ticket["severity"] = severity
        if customer_impact:
            ticket["customer_impact"] = customer_impact
        settings = self.settings_mgr.get_settings()
        prio = PriorityEngine.recalculate_for_ticket(ticket, ts, settings, business_impact=business_impact)
        ticket["priority"] = prio.priority
        ticket["priority_score"] = prio.score
        ticket["priority_factors"] = prio.factors
        ticket["priority_reason"] = prio.reason
        ticket["updated_at"] = ts.isoformat()
        saved = self.store.save_ticket(ticket)
        self.store.record_audit(session.username, "priority_recalculated", ticket_id, {"priority": prio.priority, "score": prio.score}, now=ts)
        return saved

    def escalate_ticket(
        self,
        token: Optional[str],
        ticket_id: str,
        reason: str,
        now: Optional[datetime] = None,
        claimed_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = self.access.authorize(token, "escalate_ticket", claimed_role=claimed_role)
        ts = now or datetime.now(timezone.utc)
        ticket = self.store.get_ticket(ticket_id)
        if not ticket:
            raise ValueError(f"Ticket '{ticket_id}' not found.")
        settings = self.settings_mgr.get_settings()
        levels = list(settings.get("escalation_levels", ["agent", "team_lead", "support_manager"]))
        cur = ticket.get("escalation_level", levels[0])
        idx = levels.index(cur) if cur in levels else 0
        nxt = levels[min(len(levels) - 1, idx + 1)]
        ticket["escalation_level"] = nxt
        history = list(ticket.get("escalation_history", []))
        history.append({"timestamp": ts.isoformat(), "from_level": cur, "to_level": nxt, "reason": reason, "actor": session.username})
        ticket["escalation_history"] = history
        ticket["updated_at"] = ts.isoformat()
        saved = self.store.save_ticket(ticket)
        self.store.record_audit(session.username, "ticket_escalated", ticket_id, {"to_level": nxt, "reason": reason}, now=ts)
        return saved

    def update_sla_settings(
        self,
        token: Optional[str],
        patch: Dict[str, Any],
        recalculate_existing: bool = True,
        now: Optional[datetime] = None,
        claimed_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = self.access.authorize(token, "manage_sla", claimed_role=claimed_role)
        ts = now or datetime.now(timezone.utc)
        updated_settings = self.settings_mgr.update_settings(patch)
        self.store.record_audit(
            session.username,
            "sla_settings_updated",
            None,
            {"policy_version": updated_settings["policy_version"], "keys": list(patch.keys())},
            now=ts,
        )
        if recalculate_existing:
            self.sla_monitor.run_once(now=ts)
        return updated_settings

    def upsert_agent(
        self,
        token: Optional[str],
        agent: Dict[str, Any],
        retry_queued: bool = True,
        now: Optional[datetime] = None,
        claimed_role: Optional[str] = None,
    ) -> None:
        session = self.access.authorize(token, "manage_agents", claimed_role=claimed_role)
        ts = now or datetime.now(timezone.utc)
        self.store.upsert_agent(agent)
        self.store.record_audit(session.username, "agent_updated", None, {"agent_id": agent["agent_id"], "available": agent.get("available", True)}, now=ts)
        if retry_queued:
            RoutingEngine.retry_pending_routing(self.store, self.settings_mgr.get_settings(), now=ts)
