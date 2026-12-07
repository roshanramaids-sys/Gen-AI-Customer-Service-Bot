"""RBAC-protected operational service layer for KB management and monitoring."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.config import AppConfig
from src.kb_pipeline import KnowledgeBasePipeline, PipelineRunResult
from src.monitoring import MonitoringStore
from src.scheduler import UpdateScheduler
from src.security import AccessControlManager, AuthenticatedSession


class KnowledgeBaseOperationsService:
    """Enforces RBAC on all privileged KB, configuration, and monitoring operations."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        access_control: Optional[AccessControlManager] = None,
        pipeline: Optional[KnowledgeBasePipeline] = None,
        scheduler: Optional[UpdateScheduler] = None,
        monitoring: Optional[MonitoringStore] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.access = access_control or AccessControlManager(secret_key=self.config.auth_secret_key)
        self.pipeline = pipeline or KnowledgeBasePipeline(self.config)
        self.scheduler = scheduler or UpdateScheduler(self.config)
        self.monitoring = monitoring or MonitoringStore(self.config)

    def login(self, username: str, password: str) -> str:
        return self.access.authenticate(username, password)

    def current_session(self, token: Optional[str]) -> AuthenticatedSession:
        return self.access.verify_token(token)

    def get_monitoring_dashboard(
        self, token: Optional[str], claimed_role: Optional[str] = None
    ) -> Dict[str, Any]:
        self.access.authorize(token, "view_monitoring", claimed_role=claimed_role)
        return self.monitoring.get_dashboard_snapshot(self.pipeline, self.scheduler)

    def upload_document(
        self,
        token: Optional[str],
        filename: str,
        content: bytes,
        claimed_role: Optional[str] = None,
    ) -> Path:
        self.access.authorize(token, "upload_documents", claimed_role=claimed_role)
        safe_name = Path(filename).name
        if not safe_name or safe_name in {".", ".."}:
            raise ValueError("Invalid filename")
        dest = self.config.kb_source_dir / safe_name
        dest.write_bytes(content)
        return dest

    def trigger_update(
        self,
        token: Optional[str],
        now: Optional[datetime] = None,
        eval_cases: Optional[List[Dict[str, Any]]] = None,
        llm_callable: Optional[Callable[[str], str]] = None,
        force_rebuild: bool = False,
        claimed_role: Optional[str] = None,
    ) -> PipelineRunResult:
        self.access.authorize(token, "trigger_update", claimed_role=claimed_role)
        result = self.pipeline.run_update(
            now=now,
            eval_cases=eval_cases,
            llm_callable=llm_callable,
            force_rebuild=force_rebuild,
        )
        if result.processing_status == "candidate_ready":
            self.monitoring.record_kb_update(
                success=True,
                latency_ms=result.latency_ms,
                version_id=result.version_id,
                reason="Candidate version passed quality gates",
                now=now,
            )
        elif result.processing_status == "quality_rejected":
            reasons = result.quality_result.reasons if result.quality_result else ["Quality rejected"]
            self.monitoring.record_kb_update(
                success=False,
                latency_ms=result.latency_ms,
                version_id=result.version_id,
                reason="; ".join(reasons),
                now=now,
            )
        return result

    def activate_version(
        self,
        token: Optional[str],
        version_id: str,
        now: Optional[datetime] = None,
        bypass_maintenance_window: bool = False,
        start_background_monitor: bool = True,
        claimed_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.access.authorize(token, "approve_activate", claimed_role=claimed_role)
        return self.pipeline.activate_version(
            version_id=version_id,
            now=now,
            bypass_maintenance_window=bypass_maintenance_window,
            start_background_monitor=start_background_monitor,
        )

    def rollback(
        self,
        token: Optional[str],
        target_version_id: str,
        reason: str,
        now: Optional[datetime] = None,
        claimed_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.access.authorize(token, "rollback", claimed_role=claimed_role)
        return self.pipeline.rollback_to_version(
            target_version_id=target_version_id,
            reason=reason,
            now=now,
        )

    def update_schedule_config(
        self,
        token: Optional[str],
        schedule_time: Optional[str] = None,
        timezone_name: Optional[str] = None,
        maintenance_start: Optional[str] = None,
        maintenance_end: Optional[str] = None,
        claimed_role: Optional[str] = None,
    ) -> Dict[str, str]:
        self.access.authorize(token, "manage_config", claimed_role=claimed_role)
        if schedule_time:
            self.config.update_schedule_time = schedule_time
        if timezone_name:
            self.config.update_timezone = timezone_name
        if maintenance_start:
            self.config.maintenance_window_start = maintenance_start
        if maintenance_end:
            self.config.maintenance_window_end = maintenance_end
        return {
            "update_schedule_time": self.config.update_schedule_time,
            "update_timezone": self.config.update_timezone,
            "maintenance_window_start": self.config.maintenance_window_start,
            "maintenance_window_end": self.config.maintenance_window_end,
        }
