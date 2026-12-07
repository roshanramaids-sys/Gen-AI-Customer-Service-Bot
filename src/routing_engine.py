"""Skill-based, workload-aware, and business-hours-aware ticket routing engine."""

from __future__ import annotations

from datetime import datetime, time as dt_time, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from src.sla_engine import BusinessCalendar
from src.ticket_store import TicketStore


CATEGORY_REQUIRED_SKILLS: Dict[str, List[str]] = {
    "billing": ["billing", "invoices", "refunds", "payments"],
    "refund": ["refunds", "billing", "payments"],
    "delivery_delay": ["delivery", "shipping", "tracking"],
    "damaged_product": ["damaged_product", "shipping", "delivery"],
    "technical_issue": ["technical", "errors"],
    "account_access": ["access", "technical"],
    "general_inquiry": ["technical", "billing"],
}


def _agent_in_schedule(agent: Dict[str, Any], now: datetime, settings: Dict[str, Any]) -> bool:
    if not BusinessCalendar.is_within_business_hours(now, settings):
        return False
    tz = ZoneInfo(agent.get("timezone", settings.get("timezone", "UTC")))
    local_dt = (now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)).astimezone(tz)
    sh, sm = [int(x) for x in agent.get("schedule_start", "09:00").split(":")]
    eh, em = [int(x) for x in agent.get("schedule_end", "17:00").split(":")]
    return dt_time(sh, sm) <= local_dt.time() < dt_time(eh, em)


class RoutingEngine:
    """Assigns tickets to the best eligible available agent or queues safely."""

    @staticmethod
    def route_ticket(
        ticket: Dict[str, Any],
        store: TicketStore,
        settings: Dict[str, Any],
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        ts = now or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        updated = dict(ticket)
        category = updated.get("category", "general_inquiry").lower()
        product = (updated.get("product_name") or "").lower()
        required_skills = set(CATEGORY_REQUIRED_SKILLS.get(category, ["technical"]))
        fallback_team = settings.get("fallback_team", "general_support_queue")

        # After-hours check: queue safely without losing or misassigning
        if not BusinessCalendar.is_within_business_hours(ts, settings):
            updated["status"] = "queued_after_hours"
            updated["assigned_agent"] = None
            updated["assigned_team"] = fallback_team
            updated["routing_reason"] = (
                f"After-hours request ({ts.isoformat()}); queued for next business window."
            )
            if updated.get("priority") == "Critical":
                RoutingEngine._trigger_critical_emergency(updated, ts, "after_hours_critical")
            return updated

        agents = store.list_agents()
        scored_candidates: List[Tuple[float, Dict[str, Any]]] = []

        for ag in agents:
            if not ag.get("available", True):
                continue
            if int(ag.get("current_workload", 0)) >= int(ag.get("max_workload", 5)):
                continue
            if not _agent_in_schedule(ag, ts, settings):
                continue

            ag_skills = {s.lower() for s in ag.get("skills", [])}
            ag_cats = {c.lower() for c in ag.get("categories", [])}
            ag_prods = {p.lower() for p in ag.get("products", [])}

            skill_overlap = len(required_skills & ag_skills)
            cat_match = 2.0 if category in ag_cats else 0.0
            prod_match = 1.5 if product and any(p in product for p in ag_prods) else 0.0
            if skill_overlap == 0 and cat_match == 0.0:
                continue

            load_ratio = int(ag["current_workload"]) / max(1, int(ag["max_workload"]))
            fit_score = (skill_overlap * 3.0) + cat_match + prod_match - (load_ratio * 2.0)
            scored_candidates.append((fit_score, ag))

        if scored_candidates:
            scored_candidates.sort(key=lambda item: item[0], reverse=True)
            best_score, best_agent = scored_candidates[0]
            prev_agent = updated.get("assigned_agent")
            if prev_agent != best_agent["agent_id"]:
                if prev_agent:
                    store.increment_agent_workload(prev_agent, -1)
                store.increment_agent_workload(best_agent["agent_id"], 1)

            updated["assigned_agent"] = best_agent["agent_id"]
            updated["assigned_team"] = best_agent["team"]
            updated["status"] = "assigned"
            updated["assigned_at"] = ts.isoformat()
            updated["routing_reason"] = (
                f"Assigned to {best_agent['name']} ({best_agent['team']}) "
                f"[fit_score={best_score:.2f}, workload={best_agent['current_workload'] + 1}/{best_agent['max_workload']}]."
            )
            return updated

        # No suitable available agent -> route to fallback queue
        updated["assigned_agent"] = None
        updated["assigned_team"] = fallback_team
        updated["status"] = "queued"
        updated["routing_reason"] = (
            f"No eligible available agent with capacity for category '{category}'; "
            f"placed in fallback queue '{fallback_team}'."
        )
        if updated.get("priority") == "Critical":
            RoutingEngine._trigger_critical_emergency(updated, ts, "no_agent_for_critical")
        return updated

    @staticmethod
    def _trigger_critical_emergency(ticket: Dict[str, Any], ts: datetime, reason: str) -> None:
        history = list(ticket.get("escalation_history", []))
        if not any(h.get("reason") == reason for h in history):
            prev_level = ticket.get("escalation_level", "agent")
            ticket["escalation_level"] = "team_lead"
            history.append(
                {
                    "timestamp": ts.isoformat(),
                    "from_level": prev_level,
                    "to_level": "team_lead",
                    "reason": reason,
                }
            )
            ticket["escalation_history"] = history

    @staticmethod
    def retry_pending_routing(
        store: TicketStore,
        settings: Dict[str, Any],
        now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Retry routing for queued or after-hours tickets when availability/capacity changes."""
        ts = now or datetime.now(timezone.utc)
        retried: List[Dict[str, Any]] = []
        pending = [
            t for t in store.list_tickets(unresolved_only=True)
            if t.get("status") in {"queued", "queued_after_hours"} and not t.get("assigned_agent")
        ]
        for ticket in pending:
            routed = RoutingEngine.route_ticket(ticket, store, settings, now=ts)
            if routed.get("assigned_agent") or routed.get("status") != ticket.get("status"):
                routed["updated_at"] = ts.isoformat()
                saved = store.save_ticket(routed)
                store.record_audit("routing_engine", "routing_retry", saved["ticket_id"], {"status": saved["status"], "agent": saved["assigned_agent"]}, now=ts)
                retried.append(saved)
        return retried
