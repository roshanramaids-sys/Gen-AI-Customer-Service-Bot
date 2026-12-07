"""Intelligent escalation engine with business-hours queues, 15-min unresolved auto-escalation, and injectable clock."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from src.config import AppConfig
from src.security import AccessControlManager, SensitiveDataMasker
from src.sentiment_analyzer import MultilingualSentimentAnalyzer, SentimentAnalysisResult
from src.sla_engine import BusinessCalendar
from src.ticket_store import TicketSettingsManager, TicketStore


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


class IntelligentEscalationEngine:
    """Manages sentiment-aware, high-risk, after-hours, and 15-minute unresolved escalations."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        store: Optional[TicketStore] = None,
        settings_manager: Optional[TicketSettingsManager] = None,
        analyzer: Optional[MultilingualSentimentAnalyzer] = None,
        access_control: Optional[AccessControlManager] = None,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.store = store or TicketStore(self.config)
        self.settings_mgr = settings_manager or TicketSettingsManager(self.config)
        self.analyzer = analyzer or MultilingualSentimentAnalyzer(self.config)
        self.access = access_control or AccessControlManager(secret_key=self.config.auth_secret_key)
        self.clock = clock or _default_clock
        self.masker = SensitiveDataMasker(
            enabled=self.config.mask_sensitive_data,
            custom_patterns=self.config.custom_mask_patterns,
        )

    def _now_utc(self, now: Optional[datetime] = None) -> datetime:
        ts = now if now is not None else self.clock()
        return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)

    def _create_idempotent_escalation(
        self,
        conversation_id: str,
        ticket_id: Optional[str],
        idempotency_key: str,
        reason: str,
        activated_condition: str,
        severity: str,
        priority: str,
        summary: str,
        evidence_refs: List[str],
        analysis: Optional[SentimentAnalysisResult],
        assigned_queue: str,
        scheduled_for: Optional[str],
        status: str,
        ts: datetime,
    ) -> TupleDict:
        existing = self.store.get_escalation_by_idempotency_key(idempotency_key)
        if existing is not None:
            return {"created": False, "escalation": existing}

        esc = {
            "escalation_id": f"ESC-{uuid.uuid4().hex[:8].upper()}",
            "conversation_id": conversation_id,
            "ticket_id": ticket_id,
            "idempotency_key": idempotency_key,
            "reason": self.masker.mask_text(reason),
            "activated_condition": activated_condition,
            "severity": severity,
            "priority": priority,
            "timestamp": ts.isoformat(),
            "conversation_summary": self.masker.mask_text(summary),
            "evidence_refs": list(evidence_refs),
            "sentiment_label": analysis.sentiment_label if analysis else None,
            "emotion_labels": analysis.emotion_labels if analysis else [],
            "confidence": analysis.sentiment_confidence if analysis else None,
            "assigned_queue": assigned_queue,
            "scheduled_for": scheduled_for,
            "status": status,
            "created_at": ts.isoformat(),
            "resolved_at": None,
        }
        saved = self.store.save_escalation(esc)
        self.store.record_audit(
            "escalation_engine",
            "escalation_created",
            ticket_id,
            {
                "escalation_id": saved["escalation_id"],
                "condition": activated_condition,
                "queue": assigned_queue,
                "status": status,
            },
            now=ts,
        )
        return {"created": True, "escalation": saved}

    def route_queue_for_complaint(
        self,
        is_urgent_or_high_risk: bool,
        ts: datetime,
        settings: Dict[str, Any],
    ) -> Dict[str, Optional[str]]:
        in_hours = BusinessCalendar.is_within_business_hours(ts, settings)
        if is_urgent_or_high_risk:
            if in_hours:
                return {"queue": self.config.urgent_complaint_queue, "scheduled_for": None, "status": "escalated"}
            return {"queue": self.config.on_call_queue, "scheduled_for": None, "status": "escalated_on_call"}

        if in_hours:
            return {"queue": self.config.normal_complaint_queue, "scheduled_for": None, "status": "queued"}
        next_start = BusinessCalendar.next_business_start(ts, settings)
        return {
            "queue": self.config.normal_complaint_queue,
            "scheduled_for": next_start.isoformat(),
            "status": "scheduled_next_working_day",
        }

    def process_conversation_message(
        self,
        conversation_id: str,
        message: str,
        ticket_id: Optional[str] = None,
        evidence_refs: Optional[List[str]] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Analyse message + history, update state, and trigger immediate/after-hours escalations."""
        ts = self._now_utc(now)
        settings = self.settings_mgr.get_settings()

        state = self.store.get_conversation_sentiment_state(conversation_id) or {
            "conversation_id": conversation_id,
            "history": [],
            "negative_streak": 0,
            "first_unresolved_negative_at": None,
            "resolved": False,
            "updated_at": ts.isoformat(),
        }
        unresolved_tickets = [
            t for t in self.store.list_tickets(unresolved_only=True)
            if t.get("conversation_id") == conversation_id
        ]
        unresolved_exists = bool(unresolved_tickets) or (not state.get("resolved", False) and bool(state["history"]))

        analysis = self.analyzer.analyze(
            message=message,
            history=state["history"],
            unresolved_ticket_exists=unresolved_exists,
        )

        # Update conversation history (masked)
        masked_snippet = self.masker.mask_text(message)[:240]
        state["history"].append(
            {
                "timestamp": ts.isoformat(),
                "sentiment": analysis.sentiment_label,
                "emotions": analysis.emotion_labels,
                "text_summary": masked_snippet,
            }
        )
        state["history"] = state["history"][-20:]
        state["updated_at"] = ts.isoformat()

        is_neg_or_frust = (analysis.sentiment_label == "Negative") or ("Frustrated" in analysis.emotion_labels)
        if is_neg_or_frust and not state.get("resolved"):
            state["negative_streak"] = int(state.get("negative_streak", 0)) + 1
            if not state.get("first_unresolved_negative_at"):
                state["first_unresolved_negative_at"] = ts.isoformat()
        elif analysis.sentiment_label == "Positive":
            state["negative_streak"] = 0

        self.store.save_conversation_sentiment_state(state)

        escalations_created: List[Dict[str, Any]] = []
        linked_tid = ticket_id or (unresolved_tickets[0]["ticket_id"] if unresolved_tickets else None)

        # 1. Immediate high-risk escalation (even when calm/neutral/positive)
        for risk in analysis.risk_indicators:
            q_info = self.route_queue_for_complaint(is_urgent_or_high_risk=True, ts=ts, settings=settings)
            out = self._create_idempotent_escalation(
                conversation_id=conversation_id,
                ticket_id=linked_tid,
                idempotency_key=f"{conversation_id}:high_risk:{risk}",
                reason=f"Verified high-risk condition detected: {risk}",
                activated_condition=risk,
                severity="critical",
                priority="Critical",
                summary=masked_snippet,
                evidence_refs=evidence_refs or [],
                analysis=analysis,
                assigned_queue=q_info["queue"] or self.config.on_call_queue,
                scheduled_for=q_info["scheduled_for"],
                status=q_info["status"] or "escalated",
                ts=ts,
            )
            if out["created"]:
                escalations_created.append(out["escalation"])

        # 2. Repeated negative threshold escalation
        if state["negative_streak"] >= self.config.repeated_negative_threshold and not state.get("resolved"):
            is_urg = "Urgent" in analysis.emotion_labels
            q_info = self.route_queue_for_complaint(is_urgent_or_high_risk=is_urg, ts=ts, settings=settings)
            out = self._create_idempotent_escalation(
                conversation_id=conversation_id,
                ticket_id=linked_tid,
                idempotency_key=f"{conversation_id}:repeated_negative",
                reason=f"Repeated negative/frustrated messages ({state['negative_streak']} consecutive).",
                activated_condition="repeated_negative",
                severity="high",
                priority="High",
                summary=masked_snippet,
                evidence_refs=evidence_refs or [],
                analysis=analysis,
                assigned_queue=q_info["queue"] or self.config.normal_complaint_queue,
                scheduled_for=q_info["scheduled_for"],
                status=q_info["status"] or "escalated",
                ts=ts,
            )
            if out["created"]:
                escalations_created.append(out["escalation"])

        # 3. Urgent complaint outside/inside business hours (when not already escalated above)
        queue_routing = None
        if not escalations_created and (is_neg_or_frust or "Urgent" in analysis.emotion_labels):
            is_urg = "Urgent" in analysis.emotion_labels
            queue_routing = self.route_queue_for_complaint(is_urgent_or_high_risk=is_urg, ts=ts, settings=settings)
            if is_urg and not BusinessCalendar.is_within_business_hours(ts, settings):
                out = self._create_idempotent_escalation(
                    conversation_id=conversation_id,
                    ticket_id=linked_tid,
                    idempotency_key=f"{conversation_id}:urgent_after_hours",
                    reason="Urgent complaint received outside business hours; routed to on-call queue.",
                    activated_condition="urgent_after_hours",
                    severity="high",
                    priority="High",
                    summary=masked_snippet,
                    evidence_refs=evidence_refs or [],
                    analysis=analysis,
                    assigned_queue=self.config.on_call_queue,
                    scheduled_for=None,
                    status="escalated_on_call",
                    ts=ts,
                )
                if out["created"]:
                    escalations_created.append(out["escalation"])

        return {
            "analysis": analysis.to_dict(),
            "escalations_created": escalations_created,
            "queue_routing": queue_routing,
            "negative_streak": state["negative_streak"],
            "first_unresolved_negative_at": state.get("first_unresolved_negative_at"),
        }

    def resolve_conversation(self, conversation_id: str, now: Optional[datetime] = None) -> None:
        """Mark conversation resolved so pending 15-minute auto-escalation is cancelled."""
        ts = self._now_utc(now)
        state = self.store.get_conversation_sentiment_state(conversation_id)
        if state:
            state["resolved"] = True
            state["first_unresolved_negative_at"] = None
            state["negative_streak"] = 0
            state["updated_at"] = ts.isoformat()
            self.store.save_conversation_sentiment_state(state)

    def check_unresolved_negative_escalations(self, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Escalate unresolved negative/frustrated conversations older than configured threshold (default 15 min)."""
        ts = self._now_utc(now)
        settings = self.settings_mgr.get_settings()
        threshold = timedelta(minutes=self.config.unresolved_negative_escalation_minutes)
        triggered: List[Dict[str, Any]] = []

        for state in self.store.list_unresolved_negative_conversations():
            cid = state["conversation_id"]
            # Check if any associated ticket is already resolved/closed
            tickets = [t for t in self.store.list_tickets() if t.get("conversation_id") == cid]
            if tickets and all(t.get("status") in {"resolved", "closed"} for t in tickets):
                self.resolve_conversation(cid, now=ts)
                continue

            started_at = datetime.fromisoformat(state["first_unresolved_negative_at"])
            if started_at.tzinfo is None:
                started_at = started_at.replace(tzinfo=timezone.utc)

            if (ts - started_at) >= threshold:
                q_info = self.route_queue_for_complaint(is_urgent_or_high_risk=True, ts=ts, settings=settings)
                last_hist = state["history"][-1] if state["history"] else {}
                out = self._create_idempotent_escalation(
                    conversation_id=cid,
                    ticket_id=tickets[0]["ticket_id"] if tickets else None,
                    idempotency_key=f"{cid}:unresolved_negative_15m",
                    reason=(
                        f"Conversation remained negative/frustrated and unresolved for "
                        f">= {self.config.unresolved_negative_escalation_minutes} minutes."
                    ),
                    activated_condition="unresolved_negative_15m",
                    severity="high",
                    priority="High",
                    summary=str(last_hist.get("text_summary", "Unresolved negative conversation")),
                    evidence_refs=[],
                    analysis=None,
                    assigned_queue=q_info["queue"] or self.config.on_call_queue,
                    scheduled_for=q_info["scheduled_for"],
                    status=q_info["status"] or "escalated",
                    ts=ts,
                )
                if out["created"]:
                    triggered.append(out["escalation"])

        return triggered

    def list_escalations_authorized(
        self,
        token: Optional[str],
        status: Optional[str] = None,
        claimed_role: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        self.access.authorize(token, "view_tickets", claimed_role=claimed_role)
        return self.store.list_escalations(status=status)


TupleDict = Dict[str, Any]
