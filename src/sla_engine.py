"""Timezone-aware BusinessCalendar and SLA management engine."""

from __future__ import annotations

from datetime import datetime, time as dt_time, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo


def _parse_hhmm(raw: str) -> dt_time:
    hh, mm = [int(x) for x in raw.strip().split(":")]
    return dt_time(hh, mm)


def _to_utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


class BusinessCalendar:
    """Computes business-time deadlines and elapsed durations excluding weekends, holidays, and off-hours."""

    @staticmethod
    def is_working_day(local_dt: datetime, settings: Dict[str, Any]) -> bool:
        weekday = local_dt.weekday()
        weekend_days = set(settings.get("weekend_days", [5, 6]))
        working_days = set(settings.get("working_days", [0, 1, 2, 3, 4]))
        holidays = set(settings.get("holidays", []))
        if weekday in weekend_days or weekday not in working_days:
            return False
        if local_dt.date().isoformat() in holidays:
            return False
        return True

    @staticmethod
    def is_within_business_hours(dt: datetime, settings: Dict[str, Any]) -> bool:
        tz = ZoneInfo(settings.get("timezone", "UTC"))
        local_dt = _to_utc(dt).astimezone(tz)
        if not BusinessCalendar.is_working_day(local_dt, settings):
            return False
        start_t = _parse_hhmm(settings.get("business_hours_start", "09:00"))
        end_t = _parse_hhmm(settings.get("business_hours_end", "17:00"))
        return start_t <= local_dt.time() < end_t

    @staticmethod
    def next_business_start(dt: datetime, settings: Dict[str, Any]) -> datetime:
        """Return the next working-day business-hours start timestamp (in UTC)."""
        tz = ZoneInfo(settings.get("timezone", "UTC"))
        local_dt = _to_utc(dt).astimezone(tz)
        start_t = _parse_hhmm(settings.get("business_hours_start", "09:00"))
        end_t = _parse_hhmm(settings.get("business_hours_end", "17:00"))

        if BusinessCalendar.is_working_day(local_dt, settings):
            if local_dt.time() < start_t:
                return datetime.combine(local_dt.date(), start_t, tzinfo=tz).astimezone(timezone.utc)
            if start_t <= local_dt.time() < end_t:
                return local_dt.astimezone(timezone.utc)

        probe_date = local_dt.date() + timedelta(days=1)
        for _ in range(3650):
            probe_dt = datetime.combine(probe_date, start_t, tzinfo=tz)
            if BusinessCalendar.is_working_day(probe_dt, settings):
                return probe_dt.astimezone(timezone.utc)
            probe_date += timedelta(days=1)
        return _to_utc(dt)

    @staticmethod
    def add_business_minutes(start_dt: datetime, minutes: float, settings: Dict[str, Any]) -> datetime:
        tz = ZoneInfo(settings.get("timezone", "UTC"))
        current = _to_utc(start_dt).astimezone(tz)
        start_t = _parse_hhmm(settings.get("business_hours_start", "09:00"))
        end_t = _parse_hhmm(settings.get("business_hours_end", "17:00"))

        remaining = max(0.0, float(minutes))
        if remaining == 0.0:
            return current.astimezone(timezone.utc)

        guard_days = 0
        while remaining > 1e-9 and guard_days < 3650:
            if not BusinessCalendar.is_working_day(current, settings):
                next_day = (current + timedelta(days=1)).date()
                current = datetime.combine(next_day, start_t, tzinfo=tz)
                guard_days += 1
                continue

            win_start = datetime.combine(current.date(), start_t, tzinfo=tz)
            win_end = datetime.combine(current.date(), end_t, tzinfo=tz)
            if win_end <= win_start:
                raise ValueError("business_hours_end must be after business_hours_start")

            if current < win_start:
                current = win_start
            if current >= win_end:
                next_day = (current + timedelta(days=1)).date()
                current = datetime.combine(next_day, start_t, tzinfo=tz)
                guard_days += 1
                continue

            avail = (win_end - current).total_seconds() / 60.0
            if remaining <= avail + 1e-9:
                current = current + timedelta(minutes=remaining)
                remaining = 0.0
            else:
                remaining -= avail
                next_day = (current + timedelta(days=1)).date()
                current = datetime.combine(next_day, start_t, tzinfo=tz)
                guard_days += 1

        return current.astimezone(timezone.utc)

    @staticmethod
    def business_minutes_between(start_dt: datetime, end_dt: datetime, settings: Dict[str, Any]) -> float:
        tz = ZoneInfo(settings.get("timezone", "UTC"))
        s_local = _to_utc(start_dt).astimezone(tz)
        e_local = _to_utc(end_dt).astimezone(tz)
        if e_local <= s_local:
            return 0.0

        start_t = _parse_hhmm(settings.get("business_hours_start", "09:00"))
        end_t = _parse_hhmm(settings.get("business_hours_end", "17:00"))

        total = 0.0
        cur_date = s_local.date()
        last_date = e_local.date()
        while cur_date <= last_date:
            probe = datetime.combine(cur_date, start_t, tzinfo=tz)
            if BusinessCalendar.is_working_day(probe, settings):
                win_start = datetime.combine(cur_date, start_t, tzinfo=tz)
                win_end = datetime.combine(cur_date, end_t, tzinfo=tz)
                seg_start = max(s_local, win_start)
                seg_end = min(e_local, win_end)
                if seg_end > seg_start:
                    total += (seg_end - seg_start).total_seconds() / 60.0
            cur_date += timedelta(days=1)
        return round(total, 4)


class SLAEngine:
    """Computes SLA deadlines, 75% warnings, breach escalations, and runtime recalculations."""

    @staticmethod
    def resolve_policy(priority: str, category: str, settings: Dict[str, Any]) -> Tuple[int, int]:
        policies = settings.get("sla_policies", {})
        cat_overrides = policies.get("category_overrides", {}).get(category, {})
        if priority in cat_overrides:
            pol = cat_overrides[priority]
        else:
            pol = policies.get(priority, policies.get("Medium", {"response_minutes": 120, "resolution_minutes": 480}))
        return int(pol["response_minutes"]), int(pol["resolution_minutes"])

    @staticmethod
    def compute_deadlines(
        created_at: datetime,
        priority: str,
        category: str,
        settings: Dict[str, Any],
    ) -> Dict[str, Any]:
        resp_min, res_min = SLAEngine.resolve_policy(priority, category, settings)
        resp_dl = BusinessCalendar.add_business_minutes(created_at, resp_min, settings)
        res_dl = BusinessCalendar.add_business_minutes(created_at, res_min, settings)
        return {
            "sla_policy_version": int(settings.get("policy_version", 1)),
            "sla_response_minutes": resp_min,
            "sla_resolution_minutes": res_min,
            "sla_response_deadline": resp_dl.isoformat(),
            "sla_deadline": res_dl.isoformat(),
        }

    @staticmethod
    def evaluate_ticket_sla(
        ticket: Dict[str, Any],
        now: datetime,
        settings: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Evaluate SLA warning (75%) and breach escalation idempotently."""
        events: List[Dict[str, Any]] = []
        if ticket.get("status") in {"resolved", "closed"}:
            return ticket, events

        now_utc = _to_utc(now)
        created_at = _to_utc(datetime.fromisoformat(ticket["created_at"]))
        allowed = max(1, int(ticket["sla_resolution_minutes"]))
        elapsed = BusinessCalendar.business_minutes_between(created_at, now_utc, settings)
        consumed_ratio = elapsed / allowed
        warn_threshold = float(settings.get("sla_warning_percent", 0.75))

        updated = dict(ticket)
        history = list(updated.get("escalation_history", []))
        levels = list(settings.get("escalation_levels", ["agent", "team_lead", "support_manager"]))

        # 75% warning (idempotent)
        if consumed_ratio >= warn_threshold and not updated.get("sla_warning_sent"):
            updated["sla_warning_sent"] = True
            updated["sla_warning_at"] = now_utc.isoformat()
            events.append(
                {
                    "type": "sla_warning",
                    "ticket_id": updated["ticket_id"],
                    "consumed_percent": round(consumed_ratio * 100.0, 2),
                    "timestamp": now_utc.isoformat(),
                }
            )

        # Breach & escalation
        if elapsed >= allowed:
            if not updated.get("sla_breached"):
                updated["sla_breached"] = True
                updated["sla_breached_at"] = now_utc.isoformat()

            cur_level = updated.get("escalation_level", levels[0] if levels else "agent")
            try:
                cur_idx = levels.index(cur_level)
            except ValueError:
                cur_idx = 0

            # Escalate to next level only if not already recorded at that breach stage
            next_idx = min(len(levels) - 1, cur_idx + 1)
            next_level = levels[next_idx]
            already_escalated_for_breach = any(
                h.get("reason") == "sla_breach" and h.get("to_level") == next_level
                for h in history
            )
            if next_level != cur_level or not history:
                if not already_escalated_for_breach and next_idx > cur_idx:
                    updated["escalation_level"] = next_level
                    esc_entry = {
                        "timestamp": now_utc.isoformat(),
                        "from_level": cur_level,
                        "to_level": next_level,
                        "reason": "sla_breach",
                        "policy_version": int(settings.get("policy_version", 1)),
                    }
                    history.append(esc_entry)
                    updated["escalation_history"] = history
                    events.append(
                        {
                            "type": "sla_breach_escalation",
                            "ticket_id": updated["ticket_id"],
                            "from_level": cur_level,
                            "to_level": next_level,
                            "timestamp": now_utc.isoformat(),
                        }
                    )
            elif not any(h.get("reason") == "sla_breach" for h in history):
                esc_entry = {
                    "timestamp": now_utc.isoformat(),
                    "from_level": cur_level,
                    "to_level": cur_level,
                    "reason": "sla_breach",
                    "policy_version": int(settings.get("policy_version", 1)),
                }
                history.append(esc_entry)
                updated["escalation_history"] = history
                events.append(
                    {
                        "type": "sla_breach",
                        "ticket_id": updated["ticket_id"],
                        "level": cur_level,
                        "timestamp": now_utc.isoformat(),
                    }
                )

        updated["updated_at"] = now_utc.isoformat()
        return updated, events

    @staticmethod
    def recalculate_ticket_for_policy(
        ticket: Dict[str, Any],
        now: datetime,
        settings: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Recalculate deadlines and SLA state for an existing open ticket under updated runtime settings."""
        if ticket.get("status") in {"resolved", "closed"}:
            return ticket, []

        created_at = _to_utc(datetime.fromisoformat(ticket["created_at"]))
        dl_info = SLAEngine.compute_deadlines(
            created_at=created_at,
            priority=ticket["priority"],
            category=ticket["category"],
            settings=settings,
        )
        updated = dict(ticket)
        # Preserve original SLA deadline if not yet set
        if not updated.get("sla_original_deadline"):
            updated["sla_original_deadline"] = updated.get("sla_deadline")
        updated.update(dl_info)

        # Reset warning/breach ONLY if the new policy makes it no longer warned/breached,
        # never creating duplicate warning events if already sent.
        now_utc = _to_utc(now)
        elapsed = BusinessCalendar.business_minutes_between(created_at, now_utc, settings)
        allowed = max(1, int(updated["sla_resolution_minutes"]))
        warn_threshold = float(settings.get("sla_warning_percent", 0.75))
        if elapsed / allowed < warn_threshold:
            updated["sla_warning_sent"] = False
            updated["sla_warning_at"] = None
        if elapsed < allowed:
            updated["sla_breached"] = False
            updated["sla_breached_at"] = None

        return SLAEngine.evaluate_ticket_sla(updated, now_utc, settings)
