"""Persistent background job queue for long-running (>30s) multimodal processing."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.config import AppConfig
from src.security import SensitiveDataMasker


class BackgroundJobQueue:
    """Manages queued, processing, completed, failed, and expired analysis jobs."""

    VALID_STATES = {"queued", "processing", "completed", "failed", "expired"}

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self._lock = threading.Lock()
        self._threads: Dict[str, threading.Thread] = {}
        self.masker = SensitiveDataMasker(
            enabled=self.config.mask_sensitive_data,
            custom_patterns=self.config.custom_mask_patterns,
        )

    @property
    def jobs_path(self) -> Path:
        return self.config.kb_state_dir / "background_jobs.json"

    def _now_utc(self, now: Optional[datetime] = None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)

    def _read_jobs(self) -> Dict[str, Dict[str, Any]]:
        if not self.jobs_path.exists():
            return {}
        try:
            data = json.loads(self.jobs_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_jobs(self, jobs: Dict[str, Dict[str, Any]]) -> None:
        self.jobs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.jobs_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.jobs_path)

    def _request_hash(self, customer_message: str, file_ids: List[str]) -> str:
        payload = json.dumps({"msg": customer_message, "files": sorted(file_ids)}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_job(self, job_id: str, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
        ts = self._now_utc(now)
        with self._lock:
            jobs = self._read_jobs()
            job = jobs.get(job_id)
            if not job:
                return None
            if job["status"] in {"queued", "completed", "failed"} and job.get("expires_at"):
                if ts >= datetime.fromisoformat(job["expires_at"]):
                    job["status"] = "expired"
                    jobs[job_id] = job
                    self._write_jobs(jobs)
            return dict(job)

    def list_jobs(self, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        ts = self._now_utc(now)
        with self._lock:
            jobs = self._read_jobs()
            changed = False
            for jid, job in jobs.items():
                if job["status"] in {"queued", "completed", "failed"} and job.get("expires_at"):
                    if ts >= datetime.fromisoformat(job["expires_at"]):
                        job["status"] = "expired"
                        changed = True
            if changed:
                self._write_jobs(jobs)
            return sorted(jobs.values(), key=lambda j: j.get("created_at", ""), reverse=True)

    def _run_worker(
        self,
        job_id: str,
        customer_message: str,
        file_ids: List[str],
        worker_fn: Callable[[str, List[str]], Dict[str, Any]],
        done_event: Optional[threading.Event] = None,
    ) -> None:
        with self._lock:
            jobs = self._read_jobs()
            if job_id in jobs:
                jobs[job_id]["status"] = "processing"
                jobs[job_id]["started_at"] = self._now_utc().isoformat()
                self._write_jobs(jobs)

        try:
            result = worker_fn(customer_message, file_ids)
            safe_result = self.masker.mask_dict(result)
            with self._lock:
                jobs = self._read_jobs()
                if job_id in jobs:
                    jobs[job_id]["status"] = "completed"
                    jobs[job_id]["completed_at"] = self._now_utc().isoformat()
                    jobs[job_id]["result"] = safe_result
                    self._write_jobs(jobs)
        except Exception as exc:
            safe_err = self.masker.mask_text(str(exc))
            with self._lock:
                jobs = self._read_jobs()
                if job_id in jobs:
                    jobs[job_id]["status"] = "failed"
                    jobs[job_id]["completed_at"] = self._now_utc().isoformat()
                    jobs[job_id]["error"] = safe_err
                    self._write_jobs(jobs)
        finally:
            if done_event is not None:
                done_event.set()

    def submit_or_run(
        self,
        customer_message: str,
        file_ids: List[str],
        worker_fn: Callable[[str, List[str]], Dict[str, Any]],
        estimated_duration_seconds: float = 0.0,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Run synchronously up to processing_timeout_seconds, or offload to background queue."""
        ts = self._now_utc(now)
        req_hash = self._request_hash(customer_message, file_ids)

        with self._lock:
            jobs = self._read_jobs()
            for existing in jobs.values():
                if existing.get("request_hash") == req_hash and existing.get("status") in {"queued", "processing"}:
                    return {
                        "queued": True,
                        "duplicate_prevented": True,
                        "job_id": existing["job_id"],
                        "status": existing["status"],
                        "message": "An identical evidence analysis request is already in progress.",
                    }

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            expires_at = ts + timedelta(hours=self.config.file_retention_hours)
            jobs[job_id] = {
                "job_id": job_id,
                "request_hash": req_hash,
                "customer_message": self.masker.mask_text(customer_message),
                "file_ids": list(file_ids),
                "status": "queued",
                "created_at": ts.isoformat(),
                "expires_at": expires_at.isoformat(),
                "result": None,
                "error": None,
            }
            self._write_jobs(jobs)

        done_event = threading.Event()
        thread = threading.Thread(
            target=self._run_worker,
            args=(job_id, customer_message, file_ids, worker_fn, done_event),
            name=f"bg-{job_id}",
            daemon=True,
        )
        self._threads[job_id] = thread
        thread.start()

        timeout = self.config.processing_timeout_seconds
        if self.config.background_processing_enabled and estimated_duration_seconds > timeout:
            return {
                "queued": True,
                "job_id": job_id,
                "status": "queued",
                "message": (
                    f"Processing is expected to exceed {int(timeout)} seconds and has been moved to "
                    f"the background queue. Track status with Job ID: {job_id}."
                ),
            }

        finished = done_event.wait(timeout=max(0.01, timeout) if self.config.background_processing_enabled else None)
        if not finished:
            return {
                "queued": True,
                "job_id": job_id,
                "status": "processing",
                "message": (
                    f"Processing exceeded {int(timeout)} seconds and is continuing in the background. "
                    f"Track status with Job ID: {job_id}."
                ),
            }

        job = self.get_job(job_id)
        return {
            "queued": False,
            "job_id": job_id,
            "status": job["status"] if job else "failed",
            "result": job.get("result") if job else None,
            "error": job.get("error") if job else "Job state missing",
        }

    def recover_jobs(
        self,
        worker_fn: Callable[[str, List[str]], Dict[str, Any]],
        now: Optional[datetime] = None,
    ) -> List[str]:
        """Re-dispatch queued or interrupted 'processing' jobs after an application restart."""
        ts = self._now_utc(now)
        recovered: List[str] = []
        with self._lock:
            jobs = self._read_jobs()
            to_run: List[Dict[str, Any]] = []
            for job_id, job in jobs.items():
                if job.get("status") in {"queued", "processing"}:
                    if job.get("expires_at") and ts >= datetime.fromisoformat(job["expires_at"]):
                        job["status"] = "expired"
                        continue
                    job["status"] = "queued"
                    to_run.append(dict(job))
                    recovered.append(job_id)
            self._write_jobs(jobs)

        for job in to_run:
            thread = threading.Thread(
                target=self._run_worker,
                args=(job["job_id"], job["customer_message"], job["file_ids"], worker_fn, None),
                name=f"recover-{job['job_id']}",
                daemon=True,
            )
            self._threads[job["job_id"]] = thread
            thread.start()
        return recovered
