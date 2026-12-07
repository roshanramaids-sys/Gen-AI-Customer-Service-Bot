"""Transparent, configurable ticket priority scoring engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from src.sla_engine import BusinessCalendar


SEVERITY_SCORES = {"critical": 100.0, "high": 75.0, "medium": 45.0, "low": 15.0}
IMPACT_SCORES = {"enterprise": 100.0, "multi_user": 75.0, "single_user": 40.0, "minor": 15.0}
SENTIMENT_SCORES = {"urgent": 95.0, "angry": 80.0, "frustrated": 65.0, "neutral": 30.0, "positive": 10.0}
BUSINESS_IMPACT_SCORES = {"revenue_blocking": 100.0, "checkout_down": 95.0, "degraded": 60.0, "normal": 20.0}


@dataclass
class PriorityDecision:
    priority: str
    score: float
    factors: Dict[str, float]
    reason: str


class PriorityEngine:
    """Calculates and recalculates ticket priority from weighted operational factors."""

    @staticmethod
    def calculate(
        severity: str,
        customer_impact: str,
        sentiment: str,
        waiting_minutes: float,
        sla_remaining_ratio: float,
        business_impact: str,
        settings: Dict[str, Any],
    ) -> PriorityDecision:
        weights = settings.get("priority_weights", {})
        thresholds = settings.get("priority_thresholds", {})

        sev_s = SEVERITY_SCORES.get(severity.lower(), 45.0)
        imp_s = IMPACT_SCORES.get(customer_impact.lower(), 40.0)
        sent_s = SENTIMENT_SCORES.get(sentiment.lower(), 30.0)
        wait_s = min(100.0, max(0.0, (float(waiting_minutes) / 180.0) * 100.0))
        sla_s = min(100.0, max(0.0, (1.0 - float(sla_remaining_ratio)) * 100.0))
        biz_s = BUSINESS_IMPACT_SCORES.get(business_impact.lower(), 20.0)

        factors = {
            "severity": round(sev_s, 2),
            "customer_impact": round(imp_s, 2),
            "sentiment_urgency": round(sent_s, 2),
            "waiting_time": round(wait_s, 2),
            "sla_remaining": round(sla_s, 2),
            "business_impact": round(biz_s, 2),
        }

        score = (
            sev_s * float(weights.get("severity", 0.40))
            + imp_s * float(weights.get("customer_impact", 0.25))
            + sent_s * float(weights.get("sentiment_urgency", 0.10))
            + wait_s * float(weights.get("waiting_time", 0.10))
            + sla_s * float(weights.get("sla_remaining", 0.05))
            + biz_s * float(weights.get("business_impact", 0.10))
        )
        score = round(min(100.0, max(0.0, score)), 2)

        ordered = sorted(thresholds.items(), key=lambda kv: float(kv[1]), reverse=True)
        selected = "Low"
        for level, min_score in ordered:
            if score >= float(min_score):
                selected = level
                break

        top_factors = sorted(factors.items(), key=lambda kv: kv[1], reverse=True)[:2]
        reason = (
            f"Score {score:.1f} -> {selected} (primary drivers: "
            f"{top_factors[0][0]}={top_factors[0][1]}, {top_factors[1][0]}={top_factors[1][1]})"
        )
        return PriorityDecision(priority=selected, score=score, factors=factors, reason=reason)

    @staticmethod
    def recalculate_for_ticket(
        ticket: Dict[str, Any],
        now: datetime,
        settings: Dict[str, Any],
        business_impact: str = "normal",
    ) -> PriorityDecision:
        created_at = datetime.fromisoformat(ticket["created_at"])
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        now_utc = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)

        waiting_min = max(0.0, (now_utc - created_at).total_seconds() / 60.0)
        elapsed_biz = BusinessCalendar.business_minutes_between(created_at, now_utc, settings)
        allowed = max(1, int(ticket.get("sla_resolution_minutes", 480)))
        remaining_ratio = max(0.0, 1.0 - (elapsed_biz / allowed))

        return PriorityEngine.calculate(
            severity=ticket.get("severity", "medium"),
            customer_impact=ticket.get("customer_impact", "single_user"),
            sentiment=ticket.get("sentiment", "neutral"),
            waiting_minutes=waiting_min,
            sla_remaining_ratio=remaining_ratio,
            business_impact=business_impact,
            settings=settings,
        )
