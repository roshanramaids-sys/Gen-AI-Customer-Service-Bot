"""Monitoring and observability store for chatbot and KB pipeline metrics."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import AppConfig
from src.security import SensitiveDataMasker


class MonitoringStore:
    """Persists real-time operational metrics, latency, escalations, and update history."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self.masker = SensitiveDataMasker(
            enabled=self.config.mask_sensitive_data,
            custom_patterns=self.config.custom_mask_patterns,
        )

    @property
    def metrics_path(self) -> Path:
        return self.config.kb_state_dir / "monitoring_metrics.json"

    def _default_state(self) -> Dict[str, Any]:
        return {
            "chat_requests": 0,
            "chat_latencies_ms": [],
            "retrieval_confidences": [],
            "low_confidence_count": 0,
            "escalation_events": [],
            "injection_detections": 0,
            "kb_update_latencies_ms": [],
            "update_failures": 0,
            "retry_count": 0,
            "last_successful_update": None,
            "last_failed_update": None,
            "recent_events": [],
        }

    def _load(self) -> Dict[str, Any]:
        if not self.metrics_path.exists():
            return self._default_state()
        try:
            data = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            base = self._default_state()
            base.update(data)
            return base
        except Exception:
            return self._default_state()

    def _save(self, state: Dict[str, Any]) -> None:
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.metrics_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.metrics_path)

    def _now_iso(self, now: Optional[datetime] = None) -> str:
        ts = now or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.isoformat()

    def record_chat_interaction(
        self,
        payload: Dict[str, Any],
        now: Optional[datetime] = None,
    ) -> None:
        state = self._load()
        state["chat_requests"] += 1
        state["chat_latencies_ms"].append(float(payload.get("latency_ms", 0.0)))
        state["chat_latencies_ms"] = state["chat_latencies_ms"][-200:]

        conf = float(payload.get("confidence", 0.0))
        state["retrieval_confidences"].append(conf)
        state["retrieval_confidences"] = state["retrieval_confidences"][-200:]

        if payload.get("low_confidence"):
            state["low_confidence_count"] += 1

        if payload.get("prompt_injection_detected"):
            state["injection_detections"] += 1

        if payload.get("escalated"):
            state["escalation_events"].append(
                {
                    "timestamp": self._now_iso(now),
                    "query": self.masker.mask_text(str(payload.get("query", ""))),
                    "confidence": conf,
                    "reason": "Low retrieval confidence",
                }
            )
            state["escalation_events"] = state["escalation_events"][-100:]

        self._save(state)

    def record_kb_update(
        self,
        success: bool,
        latency_ms: float,
        version_id: Optional[str] = None,
        reason: Optional[str] = None,
        retry_increment: int = 0,
        now: Optional[datetime] = None,
    ) -> None:
        state = self._load()
        ts_iso = self._now_iso(now)
        state["kb_update_latencies_ms"].append(float(latency_ms))
        state["kb_update_latencies_ms"] = state["kb_update_latencies_ms"][-100:]
        state["retry_count"] += int(retry_increment)

        if success:
            state["last_successful_update"] = {
                "timestamp": ts_iso,
                "version_id": version_id,
                "latency_ms": latency_ms,
            }
        else:
            state["update_failures"] += 1
            state["last_failed_update"] = {
                "timestamp": ts_iso,
                "version_id": version_id,
                "reason": self.masker.mask_text(reason or "Update failed"),
            }

        state["recent_events"].append(
            {
                "timestamp": ts_iso,
                "type": "kb_update_success" if success else "kb_update_failure",
                "version_id": version_id,
                "detail": self.masker.mask_text(reason or "OK"),
            }
        )
        state["recent_events"] = state["recent_events"][-100:]
        self._save(state)

    def get_dashboard_snapshot(self, pipeline: Any, scheduler: Any) -> Dict[str, Any]:
        """Assemble real operational metrics from MonitoringStore, Pipeline, and Scheduler."""
        state = self._load()
        active = pipeline.get_active_version()
        versions = pipeline.list_versions()
        candidate = next(
            (v for v in versions if v.get("activation_status") in {"pending_activation", "queued_for_maintenance"}),
            None,
        )
        quarantine_log = pipeline._read_json(pipeline.quarantine_log_path, [])
        rollback_history = pipeline._read_json(pipeline.rollback_history_path, [])
        sched_state = scheduler.get_state()

        chat_lats = state["chat_latencies_ms"]
        kb_lats = state["kb_update_latencies_ms"]
        confs = state["retrieval_confidences"]

        avg_chat_latency = round(sum(chat_lats) / len(chat_lats), 2) if chat_lats else None
        avg_kb_latency = round(sum(kb_lats) / len(kb_lats), 2) if kb_lats else None
        avg_confidence = round(sum(confs) / len(confs), 4) if confs else None

        health_status = "healthy" if active else "uninitialized"
        if sched_state.get("pending_retry") and sched_state["pending_retry"].get("final_status") == "failed_exhausted":
            health_status = "degraded"

        return {
            "system_health": health_status,
            "active_version": active,
            "candidate_version": candidate,
            "versions": versions,
            "chat_requests": state["chat_requests"],
            "avg_chat_latency_ms": avg_chat_latency,
            "last_chat_latency_ms": chat_lats[-1] if chat_lats else None,
            "avg_retrieval_confidence": avg_confidence,
            "last_retrieval_confidence": confs[-1] if confs else None,
            "low_confidence_count": state["low_confidence_count"],
            "escalation_count": len(state["escalation_events"]),
            "escalation_events": state["escalation_events"][-20:],
            "injection_detections": state["injection_detections"],
            "avg_kb_update_latency_ms": avg_kb_latency,
            "update_failures": state["update_failures"],
            "retry_count": state["retry_count"],
            "pending_retry": sched_state.get("pending_retry"),
            "last_successful_update": state["last_successful_update"],
            "last_failed_update": state["last_failed_update"],
            "quarantined_count": len(quarantine_log),
            "quarantine_log": quarantine_log[-20:],
            "rollback_history": rollback_history[-20:],
            "within_maintenance_window": pipeline.is_within_maintenance_window(),
            "recent_events": state["recent_events"][-20:],
        }
