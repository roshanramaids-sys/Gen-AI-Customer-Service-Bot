"""Configurable update scheduler with overlap lock and 15/30/60-minute retry backoff."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from src.config import AppConfig
from src.security import SensitiveDataMasker


class UpdateScheduler:
    """Manages scheduled KB updates, overlap prevention, and deterministic retry backoff."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self._lock = threading.Lock()
        self._masker = SensitiveDataMasker(enabled=self.config.mask_sensitive_data)

    @property
    def state_path(self) -> Path:
        return self.config.kb_state_dir / "scheduler_state.json"

    def _now_utc(self, now: Optional[datetime] = None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)

    def get_state(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return {
                "last_scheduled_run_date": None,
                "pending_retry": None,
                "retry_history": [],
                "is_running": False,
            }
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return {
                "last_scheduled_run_date": None,
                "pending_retry": None,
                "retry_history": [],
                "is_running": False,
            }

    def _save_state(self, state: Dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def is_schedule_due(self, now: Optional[datetime] = None) -> bool:
        ts = self._now_utc(now)
        tz = ZoneInfo(self.config.update_timezone)
        local_dt = ts.astimezone(tz)
        sched_h, sched_m = [int(x) for x in self.config.update_schedule_time.split(":")]
        scheduled_dt = local_dt.replace(hour=sched_h, minute=sched_m, second=0, microsecond=0)

        state = self.get_state()
        today_str = local_dt.date().isoformat()
        if state.get("last_scheduled_run_date") == today_str:
            return False
        return local_dt >= scheduled_dt

    def is_retry_due(self, now: Optional[datetime] = None) -> bool:
        state = self.get_state()
        pending = state.get("pending_retry")
        if not pending or pending.get("final_status") != "scheduled":
            return False
        ts = self._now_utc(now)
        due_at = datetime.fromisoformat(pending["scheduled_retry_time"])
        return ts >= due_at

    def execute_job(
        self,
        job_fn: Callable[[datetime], Any],
        now: Optional[datetime] = None,
        is_scheduled: bool = True,
    ) -> Dict[str, Any]:
        """Run a KB update job with overlap protection and 15/30/60-min retry scheduling."""
        if not self._lock.acquire(blocking=False):
            return {"status": "skipped_overlap", "reason": "An update job is already in progress."}

        ts = self._now_utc(now)
        state = self.get_state()
        if state.get("is_running"):
            started_raw = state.get("running_started_at")
            is_stale = False
            if started_raw:
                try:
                    is_stale = (ts - datetime.fromisoformat(started_raw)) > timedelta(minutes=10)
                except Exception:
                    is_stale = True
            if not is_stale:
                self._lock.release()
                return {"status": "skipped_overlap", "reason": "An update job is already marked running."}

        state["is_running"] = True
        state["running_started_at"] = ts.isoformat()
        self._save_state(state)

        try:
            result = job_fn(ts)
            tz = ZoneInfo(self.config.update_timezone)
            if is_scheduled:
                state["last_scheduled_run_date"] = ts.astimezone(tz).date().isoformat()
            state["pending_retry"] = None
            state["is_running"] = False
            self._save_state(state)
            return {"status": "succeeded", "result": result}
        except Exception as exc:
            reason = self._masker.mask_text(str(exc))
            pending = state.get("pending_retry")
            prev_attempt = int(pending["attempt_number"]) if pending else 0
            attempt = prev_attempt + 1
            intervals = self.config.retry_intervals_minutes

            if attempt <= len(intervals):
                delay_min = intervals[attempt - 1]
                next_retry_at = ts + timedelta(minutes=delay_min)
                retry_entry = {
                    "attempt_number": attempt,
                    "failure_reason": reason,
                    "scheduled_retry_time": next_retry_at.isoformat(),
                    "delay_minutes": delay_min,
                    "final_status": "scheduled",
                }
                state["pending_retry"] = retry_entry
                state.setdefault("retry_history", []).append(retry_entry)
                state["is_running"] = False
                self._save_state(state)
                return {"status": "retry_scheduled", "retry": retry_entry}

            exhausted_entry = {
                "attempt_number": attempt,
                "failure_reason": reason,
                "scheduled_retry_time": None,
                "delay_minutes": None,
                "final_status": "failed_exhausted",
            }
            state["pending_retry"] = exhausted_entry
            state.setdefault("retry_history", []).append(exhausted_entry)
            state["is_running"] = False
            self._save_state(state)
            return {"status": "failed_exhausted", "retry": exhausted_entry}
        finally:
            if self._lock.locked():
                self._lock.release()

    def tick(
        self,
        job_fn: Callable[[datetime], Any],
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """Evaluate simulated or real clock and run due scheduled or retry jobs."""
        ts = self._now_utc(now)
        if self.is_retry_due(ts):
            return self.execute_job(job_fn, now=ts, is_scheduled=False)
        if self.is_schedule_due(ts):
            return self.execute_job(job_fn, now=ts, is_scheduled=True)
        return None
