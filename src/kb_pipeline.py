"""Production knowledge-base update pipeline: incremental ingestion, dedup, quarantine, versioning, maintenance activation, and 5-min auto-rollback."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from src.config import AppConfig
from src.langchain_helper import GroundedQAChain
from src.quality_eval import QualityEvaluator, QualityGateResult
from src.rag_metadata import chunk_text_with_metadata, parse_frontmatter, validate_document_metadata
from src.security import SensitiveDataMasker
from src.vector_store import DeterministicHashEmbedder, KnowledgeDocument, LocalVectorIndex


@dataclass
class QuarantineRecord:
    filename: str
    quarantine_path: str
    reason: str
    timestamp: str
    file_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "quarantine_path": self.quarantine_path,
            "reason": self.reason,
            "timestamp": self.timestamp,
            "file_hash": self.file_hash,
        }


@dataclass
class PipelineRunResult:
    version_id: Optional[str]
    processing_status: str  # no_changes | candidate_ready | quality_rejected | failed
    added_files: List[str] = field(default_factory=list)
    modified_files: List[str] = field(default_factory=list)
    unchanged_files: List[str] = field(default_factory=list)
    duplicate_report: List[Dict[str, str]] = field(default_factory=list)
    quarantined_files: List[Dict[str, Any]] = field(default_factory=list)
    newly_embedded_count: int = 0
    total_records: int = 0
    quality_result: Optional[QualityGateResult] = None
    latency_ms: float = 0.0
    error: Optional[str] = None


class KnowledgeBasePipeline:
    """Manages safe, versioned KB updates without disrupting the active KB."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self.embedder = DeterministicHashEmbedder()
        self.evaluator = QualityEvaluator(self.config)
        self.masker = SensitiveDataMasker(
            enabled=self.config.mask_sensitive_data,
            custom_patterns=self.config.custom_mask_patterns,
        )
        self._monitor_stop_event: Optional[threading.Event] = None
        self._monitor_thread: Optional[threading.Thread] = None

    @property
    def source_state_path(self) -> Path:
        return self.config.kb_state_dir / "source_state.json"

    @property
    def active_pointer_path(self) -> Path:
        return self.config.kb_state_dir / "active_version.json"

    @property
    def quarantine_log_path(self) -> Path:
        return self.config.kb_quarantine_dir / "quarantine_log.json"

    @property
    def rollback_history_path(self) -> Path:
        return self.config.kb_state_dir / "rollback_history.json"

    def _now_utc(self, now: Optional[datetime] = None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)

    def _sha256_bytes(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _write_json_atomic(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _quarantine_file(self, file_path: Path, reason: str, now: datetime) -> QuarantineRecord:
        raw_bytes = b""
        try:
            raw_bytes = file_path.read_bytes()
        except Exception:
            pass
        file_hash = self._sha256_bytes(raw_bytes) if raw_bytes else "unreadable"
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        dest = self.config.kb_quarantine_dir / f"{stamp}_{file_path.name}"
        shutil.move(str(file_path), str(dest))

        record = QuarantineRecord(
            filename=file_path.name,
            quarantine_path=str(dest),
            reason=self.masker.mask_text(reason),
            timestamp=now.isoformat(),
            file_hash=file_hash,
        )
        existing = self._read_json(self.quarantine_log_path, [])
        existing.append(record.to_dict())
        self._write_json_atomic(self.quarantine_log_path, existing)
        return record

    def _validate_and_extract(self, file_path: Path) -> Tuple[Optional[List[KnowledgeDocument]], Optional[str]]:
        """Validate file format, size, encoding, and structure before ingestion."""
        ext = file_path.suffix.lower()
        if ext not in self.config.allowed_extensions:
            return None, f"Unsupported file format: {ext or 'none'}"

        try:
            size = file_path.stat().st_size
        except OSError as exc:
            return None, f"Unreadable file metadata: {exc}"

        if size == 0:
            return None, "Empty document (0 bytes)"
        if size > self.config.max_document_size_bytes:
            return None, (
                f"Document exceeds max size ({size} > {self.config.max_document_size_bytes} bytes)"
            )

        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            return None, f"Corrupted or unreadable file: {exc}"

        if b"\x00" in raw_bytes:
            return None, "Corrupted binary content detected"

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
                return None, f"Invalid UTF-8 encoding: {exc}"
            try:
                decoded = raw_bytes.decode("cp1252", errors="strict")
                ascii_printable = sum(1 for ch in decoded if ch in "\r\n\t" or 32 <= ord(ch) <= 126)
                if not decoded or (ascii_printable / len(decoded)) < 0.85:
                    return None, f"Invalid UTF-8 encoding: {exc}"
                text = decoded
            except UnicodeDecodeError:
                return None, f"Invalid UTF-8 encoding: {exc}"

        if not text.strip():
            return None, "Empty document (whitespace only)"

        try:
            if ext == ".csv":
                return self._extract_csv(file_path, text)
            if ext == ".json":
                return self._extract_json(file_path, text)
            return self._extract_text(file_path, text)
        except Exception as exc:
            return None, f"Extraction failed: {exc}"

    def _extract_csv(self, file_path: Path, text: str) -> Tuple[Optional[List[KnowledgeDocument]], Optional[str]]:
        reader = csv.DictReader(text.splitlines())
        if not reader.fieldnames:
            return None, "Corrupted CSV: missing header row"
        fields_lower = {f.strip().lower() for f in reader.fieldnames if f}
        if "prompt" not in fields_lower or "response" not in fields_lower:
            return None, "Invalid CSV schema: expected 'prompt' and 'response' columns"

        docs: List[KnowledgeDocument] = []
        for idx, row in enumerate(reader):
            norm_row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            prompt_text = norm_row.get("prompt", "")
            response_text = norm_row.get("response", "")
            if not prompt_text and not response_text:
                continue
            content = f"prompt: {prompt_text}\nresponse: {response_text}"
            rec_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            docs.append(
                KnowledgeDocument(
                    page_content=content,
                    metadata={
                        "source": file_path.name,
                        "row": idx,
                        "prompt": prompt_text,
                        "response": response_text,
                        "record_hash": rec_hash,
                        "document_id": f"{file_path.stem}-{idx}",
                        "document_version": "1.0",
                        "document_title": f"FAQ: {prompt_text[:60]}",
                        "document_type": "faq",
                        "product": "all",
                        "region": self.config.rag_default_region,
                        "access_level": "public",
                        "effective_date": "1970-01-01",
                        "expiry_date": None,
                        "source_file": file_path.name,
                        "source_location": f"row-{idx}",
                        "ingestion_timestamp": datetime.now(timezone.utc).isoformat(),
                        "content_hash": rec_hash,
                        "policy_status": "active",
                    },
                )
            )
        if not docs:
            return None, "Empty CSV: no valid FAQ rows"
        return docs, None

    def _extract_json(self, file_path: Path, text: str) -> Tuple[Optional[List[KnowledgeDocument]], Optional[str]]:
        parsed = json.loads(text)
        items = parsed if isinstance(parsed, list) else [parsed]
        docs: List[KnowledgeDocument] = []
        file_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        now_iso = datetime.now(timezone.utc).isoformat()

        for idx, item in enumerate(items):
            if isinstance(item, dict) and any(
                k in item for k in ("document_id", "policy_status", "effective_date", "access_level", "content", "body")
            ):
                body = str(item.get("content") or item.get("body") or "").strip()
                if not body:
                    return None, f"Metadata document in {file_path.name} has empty content"
                meta = {
                    "document_id": item.get("document_id"),
                    "document_version": item.get("document_version"),
                    "document_title": item.get("document_title"),
                    "document_type": item.get("document_type"),
                    "product": item.get("product"),
                    "region": item.get("region"),
                    "access_level": item.get("access_level"),
                    "effective_date": item.get("effective_date"),
                    "expiry_date": item.get("expiry_date"),
                    "source_file": item.get("source_file") or file_path.name,
                    "source_location": item.get("source_location") or f"item-{idx}",
                    "ingestion_timestamp": item.get("ingestion_timestamp") or now_iso,
                    "content_hash": item.get("content_hash") or file_hash,
                    "policy_status": item.get("policy_status"),
                    "source": file_path.name,
                }
                errs = validate_document_metadata(meta, allow_undated=self.config.rag_allow_undated_documents)
                if errs:
                    return None, "Metadata validation failed: " + "; ".join(errs)
                for chunk_text, chunk_meta in chunk_text_with_metadata(body, meta):
                    docs.append(KnowledgeDocument(page_content=chunk_text, metadata=chunk_meta))
                continue

            if isinstance(item, dict) and ("prompt" in item or "question" in item):
                p = str(item.get("prompt") or item.get("question") or "").strip()
                r = str(item.get("response") or item.get("answer") or "").strip()
                content = f"prompt: {p}\nresponse: {r}"
            else:
                p = ""
                r = json.dumps(item, ensure_ascii=False)
                content = r
            if not content.strip():
                continue
            rec_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            docs.append(
                KnowledgeDocument(
                    page_content=content,
                    metadata={
                        "source": file_path.name,
                        "row": idx,
                        "prompt": p,
                        "response": r,
                        "record_hash": rec_hash,
                    },
                )
            )
        if not docs:
            return None, "Empty JSON document"
        return docs, None

    def _extract_text(self, file_path: Path, text: str) -> Tuple[Optional[List[KnowledgeDocument]], Optional[str]]:
        frontmatter, body = parse_frontmatter(text)
        if frontmatter is not None or file_path.suffix.lower() == ".md":
            if frontmatter is None:
                return None, "Metadata validation failed: Markdown policy document missing YAML frontmatter"
            file_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            now_iso = datetime.now(timezone.utc).isoformat()
            eff_val = frontmatter.get("effective_date")
            exp_val = frontmatter.get("expiry_date")
            meta = {
                "document_id": frontmatter.get("document_id"),
                "document_version": frontmatter.get("document_version"),
                "document_title": frontmatter.get("document_title"),
                "document_type": frontmatter.get("document_type"),
                "product": frontmatter.get("product"),
                "region": frontmatter.get("region"),
                "access_level": frontmatter.get("access_level"),
                "effective_date": eff_val.isoformat() if isinstance(eff_val, (date, datetime)) else eff_val,
                "expiry_date": exp_val.isoformat() if isinstance(exp_val, (date, datetime)) else exp_val,
                "source_file": frontmatter.get("source_file") or file_path.name,
                "source_location": frontmatter.get("source_location") or "body",
                "ingestion_timestamp": frontmatter.get("ingestion_timestamp") or now_iso,
                "content_hash": frontmatter.get("content_hash") or file_hash,
                "policy_status": frontmatter.get("policy_status"),
                "source": file_path.name,
            }
            errs = validate_document_metadata(meta, allow_undated=self.config.rag_allow_undated_documents)
            if errs:
                return None, "Metadata validation failed: " + "; ".join(errs)
            docs = [
                KnowledgeDocument(page_content=c_text, metadata=c_meta)
                for c_text, c_meta in chunk_text_with_metadata(body, meta)
            ]
            if not docs:
                return None, "Empty document body after frontmatter"
            return docs, None

        chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
        docs = []
        for idx, chunk in enumerate(chunks):
            rec_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
            docs.append(
                KnowledgeDocument(
                    page_content=chunk,
                    metadata={
                        "source": file_path.name,
                        "row": idx,
                        "record_hash": rec_hash,
                    },
                )
            )
        return docs, None

    def _load_cached_embeddings(self) -> Dict[str, List[float]]:
        active = self.get_active_version()
        if not active:
            return {}
        idx_dir = Path(active.get("index_path", ""))
        if not idx_dir.exists():
            return {}
        try:
            idx = LocalVectorIndex.load_local(idx_dir, embedder=self.embedder)
            cache: Dict[str, List[float]] = {}
            for doc, vec in zip(idx.documents, idx.vectors):
                rh = doc.metadata.get("record_hash")
                if rh:
                    cache[str(rh)] = vec.tolist()
            return cache
        except Exception:
            return {}

    def run_update(
        self,
        now: Optional[datetime] = None,
        eval_cases: Optional[List[Dict[str, Any]]] = None,
        llm_callable: Optional[Callable[[str], str]] = None,
        force_rebuild: bool = False,
    ) -> PipelineRunResult:
        """Scan source directory, quarantine invalid files, deduplicate, build candidate version, and run quality gates."""
        started = time.perf_counter()
        ts = self._now_utc(now)
        self.config.ensure_directories()

        prev_state: Dict[str, Dict[str, Any]] = self._read_json(self.source_state_path, {})
        eval_filename = self.config.eval_dataset_path.name

        candidate_files = sorted(
            p for p in self.config.kb_source_dir.iterdir()
            if p.is_file() and p.name != eval_filename
        )

        quarantined: List[Dict[str, Any]] = []
        valid_file_docs: Dict[str, Tuple[str, List[KnowledgeDocument], float, int]] = {}
        seen_content_hashes: Dict[str, str] = {}
        duplicate_report: List[Dict[str, str]] = []

        added_files: List[str] = []
        modified_files: List[str] = []
        unchanged_files: List[str] = []

        for file_path in candidate_files:
            docs, err = self._validate_and_extract(file_path)
            if err is not None or docs is None:
                q_rec = self._quarantine_file(file_path, err or "Validation error", ts)
                quarantined.append(q_rec.to_dict())
                continue

            file_bytes = file_path.read_bytes()
            content_hash = self._sha256_bytes(file_bytes)
            stat = file_path.stat()

            if content_hash in seen_content_hashes:
                duplicate_report.append(
                    {
                        "canonical_file": seen_content_hashes[content_hash],
                        "duplicate_file": file_path.name,
                        "content_hash": content_hash,
                    }
                )
                continue
            seen_content_hashes[content_hash] = file_path.name

            prev = prev_state.get(file_path.name)
            if prev is None:
                added_files.append(file_path.name)
            elif prev.get("content_hash") != content_hash:
                modified_files.append(file_path.name)
            else:
                unchanged_files.append(file_path.name)

            valid_file_docs[file_path.name] = (content_hash, docs, stat.st_mtime, stat.st_size)

        deleted_files = [name for name in prev_state if name not in valid_file_docs]
        active = self.get_active_version()
        if not force_rebuild and active and not added_files and not modified_files and not deleted_files and not quarantined:
            return PipelineRunResult(
                version_id=None,
                processing_status="no_changes",
                unchanged_files=unchanged_files,
                duplicate_report=duplicate_report,
                quarantined_files=quarantined,
                newly_embedded_count=0,
                total_records=int(active.get("total_records", 0)),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        all_docs: List[KnowledgeDocument] = []
        seen_record_hashes: set[str] = set()
        doc_hashes: Dict[str, str] = {}
        new_source_state: Dict[str, Dict[str, Any]] = {}

        for fname, (c_hash, docs, mtime, size) in valid_file_docs.items():
            doc_hashes[fname] = c_hash
            new_source_state[fname] = {
                "content_hash": c_hash,
                "mtime": mtime,
                "size": size,
                "doc_count": len(docs),
            }
            for doc in docs:
                rh = str(doc.metadata.get("record_hash", ""))
                if rh and rh in seen_record_hashes:
                    continue
                if rh:
                    seen_record_hashes.add(rh)
                all_docs.append(doc)

        version_id = f"v_{ts.strftime('%Y%m%d_%H%M%S')}_{len(list(self.config.kb_versions_dir.iterdir())) + 1:03d}"
        version_dir = self.config.kb_versions_dir / version_id
        index_dir = version_dir / "index"
        version_dir.mkdir(parents=True, exist_ok=True)

        cached_vectors = self._load_cached_embeddings()
        index, newly_embedded = LocalVectorIndex.from_documents(
            all_docs, embedder=self.embedder, cached_vectors=cached_vectors
        )
        index.save_local(index_dir)

        active_index_dir = Path(active["index_path"]) if active and active.get("index_path") else None
        quality_result = self.evaluator.evaluate_candidate(
            candidate_index_dir=index_dir,
            active_index_dir=active_index_dir,
            eval_cases=eval_cases,
            llm_callable=llm_callable,
        )

        processing_status = "candidate_ready" if quality_result.passed else "quality_rejected"
        activation_status = "pending_activation" if quality_result.passed else "rejected"

        metadata = {
            "version_id": version_id,
            "created_at": ts.isoformat(),
            "source_documents": sorted(valid_file_docs.keys()),
            "document_hashes": doc_hashes,
            "processing_status": processing_status,
            "quality_results": quality_result.to_dict(),
            "activation_status": activation_status,
            "duplicate_report": duplicate_report,
            "quarantined_files": quarantined,
            "newly_embedded_count": newly_embedded,
            "total_records": len(all_docs),
            "index_path": str(index_dir),
            "rollback_reason": None,
        }
        self._write_json_atomic(version_dir / "metadata.json", metadata)

        if quality_result.passed:
            self._write_json_atomic(self.source_state_path, new_source_state)

        return PipelineRunResult(
            version_id=version_id,
            processing_status=processing_status,
            added_files=added_files,
            modified_files=modified_files,
            unchanged_files=unchanged_files,
            duplicate_report=duplicate_report,
            quarantined_files=quarantined,
            newly_embedded_count=newly_embedded,
            total_records=len(all_docs),
            quality_result=quality_result,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    def get_version_metadata(self, version_id: str) -> Dict[str, Any]:
        meta_path = self.config.kb_versions_dir / version_id / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Version '{version_id}' not found")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def list_versions(self) -> List[Dict[str, Any]]:
        if not self.config.kb_versions_dir.exists():
            return []
        versions: List[Dict[str, Any]] = []
        for item in sorted(self.config.kb_versions_dir.iterdir(), reverse=True):
            meta_file = item / "metadata.json"
            if item.is_dir() and meta_file.exists():
                try:
                    versions.append(json.loads(meta_file.read_text(encoding="utf-8")))
                except Exception:
                    continue
        return versions

    def get_active_version(self) -> Optional[Dict[str, Any]]:
        data = self._read_json(self.active_pointer_path, None)
        return data if isinstance(data, dict) and data.get("version_id") else None

    def is_within_maintenance_window(self, now: Optional[datetime] = None) -> bool:
        ts = self._now_utc(now)
        tz = ZoneInfo(self.config.update_timezone)
        local_dt = ts.astimezone(tz)
        local_time = local_dt.time()

        sh, sm = [int(x) for x in self.config.maintenance_window_start.split(":")]
        eh, em = [int(x) for x in self.config.maintenance_window_end.split(":")]
        start_t = dt_time(sh, sm)
        end_t = dt_time(eh, em)

        if start_t <= end_t:
            return start_t <= local_time <= end_t
        return local_time >= start_t or local_time <= end_t

    def activate_version(
        self,
        version_id: str,
        now: Optional[datetime] = None,
        bypass_maintenance_window: bool = False,
        start_background_monitor: bool = False,
        monitor_poll_interval_seconds: float = 30.0,
        health_probe: Optional[Callable[[Path], Tuple[bool, str]]] = None,
    ) -> Dict[str, Any]:
        """Activate an approved candidate version only inside the maintenance window."""
        ts = self._now_utc(now)
        meta = self.get_version_metadata(version_id)

        if not meta.get("quality_results", {}).get("passed", False):
            raise ValueError(f"Version '{version_id}' did not pass quality tests and cannot be activated.")

        if not bypass_maintenance_window and not self.is_within_maintenance_window(ts):
            meta["activation_status"] = "queued_for_maintenance"
            self._write_json_atomic(self.config.kb_versions_dir / version_id / "metadata.json", meta)
            return {
                "activated": False,
                "status": "queued_for_maintenance",
                "reason": (
                    f"Outside maintenance window ({self.config.maintenance_window_start}-"
                    f"{self.config.maintenance_window_end} {self.config.update_timezone})."
                ),
                "version_id": version_id,
            }

        prev_active = self.get_active_version()
        prev_version_id = prev_active.get("version_id") if prev_active else None

        if prev_version_id and prev_version_id != version_id:
            try:
                prev_meta = self.get_version_metadata(prev_version_id)
                prev_meta["activation_status"] = "superseded"
                self._write_json_atomic(
                    self.config.kb_versions_dir / prev_version_id / "metadata.json", prev_meta
                )
            except FileNotFoundError:
                pass

        meta["activation_status"] = "active"
        meta["activated_at"] = ts.isoformat()
        meta["previous_version_id"] = prev_version_id
        self._write_json_atomic(self.config.kb_versions_dir / version_id / "metadata.json", meta)

        active_payload = {
            "version_id": version_id,
            "previous_version_id": prev_version_id,
            "activated_at": ts.isoformat(),
            "index_path": meta["index_path"],
            "total_records": meta["total_records"],
            "monitor_until": (
                ts + timedelta(minutes=self.config.post_activation_monitor_minutes)
            ).isoformat(),
        }
        self._write_json_atomic(self.active_pointer_path, active_payload)
        if start_background_monitor and prev_version_id:
            self.start_post_activation_monitor(
                poll_interval_seconds=monitor_poll_interval_seconds,
                health_probe=health_probe,
            )
        return {"activated": True, "status": "active", "version_id": version_id}

    def stop_post_activation_monitor(self) -> None:
        """Stop any active background post-activation health monitor."""
        if self._monitor_stop_event is not None:
            self._monitor_stop_event.set()
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=1.0)
        self._monitor_stop_event = None
        self._monitor_thread = None

    def start_post_activation_monitor(
        self,
        poll_interval_seconds: float = 30.0,
        health_probe: Optional[Callable[[Path], Tuple[bool, str]]] = None,
    ) -> threading.Thread:
        """Start a daemon background thread that monitors KB health for 5 minutes without UI traffic."""
        self.stop_post_activation_monitor()
        stop_event = threading.Event()
        self._monitor_stop_event = stop_event

        def _monitor_loop() -> None:
            while not stop_event.is_set():
                result = self.run_post_activation_health_check(health_probe=health_probe)
                if result.get("rolled_back") or not result.get("within_monitoring_window", True):
                    break
                stop_event.wait(timeout=max(0.01, poll_interval_seconds))

        thread = threading.Thread(
            target=_monitor_loop,
            name="kb-post-activation-monitor",
            daemon=True,
        )
        self._monitor_thread = thread
        thread.start()
        return thread

    def rollback_to_version(
        self,
        target_version_id: str,
        reason: str,
        now: Optional[datetime] = None,
        failed_version_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Restore a known-good KB version and record rollback diagnostics."""
        ts = self._now_utc(now)
        target_meta = self.get_version_metadata(target_version_id)
        # Verify target index loads cleanly before switching
        LocalVectorIndex.load_local(target_meta["index_path"], embedder=self.embedder)

        current = self.get_active_version()
        failed_id = failed_version_id or (current.get("version_id") if current else None)
        if failed_id and failed_id != target_version_id:
            try:
                failed_meta = self.get_version_metadata(failed_id)
                failed_meta["activation_status"] = "rolled_back"
                failed_meta["rollback_reason"] = self.masker.mask_text(reason)
                failed_meta["rolled_back_at"] = ts.isoformat()
                self._write_json_atomic(
                    self.config.kb_versions_dir / failed_id / "metadata.json", failed_meta
                )
            except FileNotFoundError:
                pass

        target_meta["activation_status"] = "active"
        target_meta["restored_at"] = ts.isoformat()
        self._write_json_atomic(
            self.config.kb_versions_dir / target_version_id / "metadata.json", target_meta
        )

        self._write_json_atomic(
            self.active_pointer_path,
            {
                "version_id": target_version_id,
                "previous_version_id": target_meta.get("previous_version_id"),
                "activated_at": ts.isoformat(),
                "index_path": target_meta["index_path"],
                "total_records": target_meta["total_records"],
                "monitor_until": None,
            },
        )

        history = self._read_json(self.rollback_history_path, [])
        event = {
            "timestamp": ts.isoformat(),
            "from_version": failed_id,
            "to_version": target_version_id,
            "reason": self.masker.mask_text(reason),
        }
        history.append(event)
        self._write_json_atomic(self.rollback_history_path, history)
        return event

    def run_post_activation_health_check(
        self,
        now: Optional[datetime] = None,
        health_probe: Optional[Callable[[Path], Tuple[bool, str]]] = None,
    ) -> Dict[str, Any]:
        """Monitor active KB health during the 5-minute post-activation window and auto-rollback on failure."""
        ts = self._now_utc(now)
        active = self.get_active_version()
        if not active:
            return {"healthy": False, "reason": "No active knowledge base version", "rolled_back": False}

        version_id = active["version_id"]
        index_path = Path(active["index_path"])
        monitor_until_raw = active.get("monitor_until")
        within_window = True
        if monitor_until_raw:
            monitor_until = datetime.fromisoformat(monitor_until_raw)
            within_window = ts <= monitor_until

        healthy = True
        failure_reason = ""
        try:
            if health_probe is not None:
                healthy, failure_reason = health_probe(index_path)
            else:
                idx = LocalVectorIndex.load_local(index_path, embedder=self.embedder)
                if not idx.documents:
                    healthy = False
                    failure_reason = "Loaded knowledge base has 0 indexed records"
                else:
                    chain = GroundedQAChain(index=idx, config=self.config, score_threshold=0.05)
                    probe_res = chain({"query": idx.documents[0].metadata.get("prompt") or idx.documents[0].page_content[:60]})
                    if not probe_res.get("source_documents"):
                        healthy = False
                        failure_reason = "Retrieval probe returned 0 source documents"
        except Exception as exc:
            healthy = False
            failure_reason = f"KB load/retrieval health check failed: {exc}"

        if not healthy and within_window and active.get("previous_version_id"):
            rb = self.rollback_to_version(
                target_version_id=active["previous_version_id"],
                reason=f"5-minute auto-rollback: {failure_reason}",
                now=ts,
                failed_version_id=version_id,
            )
            return {
                "healthy": False,
                "rolled_back": True,
                "rollback_event": rb,
                "reason": failure_reason,
            }

        return {
            "healthy": healthy,
            "rolled_back": False,
            "within_monitoring_window": within_window,
            "version_id": version_id,
            "reason": failure_reason or "OK",
        }
