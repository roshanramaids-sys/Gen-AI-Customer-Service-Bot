"""Secure customer file validation, managed temporary storage, and retention cleanup."""

from __future__ import annotations

import io
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from PIL import Image
from pypdf import PdfReader

from src.config import AppConfig
from src.security import SensitiveDataMasker


class FileValidationError(ValueError):
    """Raised when an uploaded customer file fails security or format validation."""


class FileExpiredError(FileNotFoundError):
    """Raised when attempting to access an expired or deleted upload."""


ALLOWED_MIME_BY_EXT: Dict[str, Set[str]] = {
    ".pdf": {"application/pdf"},
    ".png": {"image/png"},
    ".jpg": {"image/jpeg", "image/jpg"},
    ".jpeg": {"image/jpeg", "image/jpg"},
    ".webp": {"image/webp"},
    ".txt": {"text/plain"},
    ".csv": {"text/csv", "application/csv", "text/plain", "application/vnd.ms-excel"},
}

SUSPICIOUS_PDF_TOKENS = (b"/JavaScript", b"/JS", b"/Launch", b"/OpenAction", b"/EmbeddedFile")
SUSPICIOUS_TEXT_RE = re.compile(r"(?i)(<\s*script\b|<\?php\b|\beval\s*\(|\bpowershell\b|\bcmd\.exe\b)")


@dataclass
class StoredUpload:
    file_id: str
    original_name: str
    extension: str
    mime_type: str
    size_bytes: int
    stored_path: Path
    created_at: str
    expires_at: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_id": self.file_id,
            "original_name": self.original_name,
            "extension": self.extension,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "stored_path": str(self.stored_path),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "in_use": False,
            "deleted": False,
        }


class SecureUploadManager:
    """Validates, stores, tracks, and automatically purges customer uploads."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self.masker = SensitiveDataMasker(
            enabled=self.config.mask_sensitive_data,
            custom_patterns=self.config.custom_mask_patterns,
        )

    @property
    def upload_dir(self) -> Path:
        return self.config.temp_upload_dir

    @property
    def registry_path(self) -> Path:
        return self.upload_dir / "upload_registry.json"

    @property
    def cleanup_log_path(self) -> Path:
        return self.upload_dir / "cleanup_log.json"

    def _now_utc(self, now: Optional[datetime] = None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)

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

    def _safe_basename(self, filename: str) -> str:
        # Prevent path traversal by stripping any directory components
        raw = filename.replace("\\", "/")
        if ".." in raw.split("/"):
            raise FileValidationError("Unsafe filename: path traversal detected.")
        base = Path(raw).name.strip()
        if not base or base in {".", ".."}:
            raise FileValidationError("Invalid filename.")
        sanitized = re.sub(r"[^A-Za-z0-9._-]", "_", base)
        return sanitized

    def validate_bytes(
        self,
        filename: str,
        data: bytes,
        declared_mime: Optional[str] = None,
    ) -> str:
        """Validate extension, size, MIME type, magic signature, corruption, and suspicious payloads."""
        safe_name = self._safe_basename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in self.config.upload_allowed_extensions:
            raise FileValidationError(f"Unsupported upload format: {ext or 'none'}")

        if not data:
            raise FileValidationError("Uploaded file is empty (0 bytes).")
        if len(data) > self.config.max_upload_size_bytes:
            raise FileValidationError(
                f"Uploaded file exceeds size limit ({len(data)} > {self.config.max_upload_size_bytes} bytes)."
            )

        if declared_mime:
            norm_mime = declared_mime.split(";")[0].strip().lower()
            allowed_mimes = ALLOWED_MIME_BY_EXT.get(ext, set())
            if allowed_mimes and norm_mime not in allowed_mimes:
                raise FileValidationError(
                    f"MIME type '{norm_mime}' does not match extension '{ext}'."
                )

        # Reject executable signatures regardless of extension
        if data.startswith((b"MZ", b"\x7fELF", b"\xca\xfe\xba\xbe", b"PK\x03\x04")):
            raise FileValidationError("Unsafe file signature: executable or archive payload rejected.")

        if ext == ".pdf":
            if not data.startswith(b"%PDF-"):
                raise FileValidationError("Invalid PDF signature.")
            for token in SUSPICIOUS_PDF_TOKENS:
                if token in data:
                    raise FileValidationError(f"Unsafe PDF content detected ({token.decode('ascii', 'ignore')}).")
            try:
                reader = PdfReader(io.BytesIO(data))
                if len(reader.pages) == 0:
                    raise FileValidationError("Corrupted PDF: 0 pages.")
            except FileValidationError:
                raise
            except Exception as exc:
                raise FileValidationError(f"Corrupted or unreadable PDF: {exc}") from exc

        elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
            if ext == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise FileValidationError("Invalid PNG file signature.")
            if ext in {".jpg", ".jpeg"} and not data.startswith(b"\xff\xd8\xff"):
                raise FileValidationError("Invalid JPEG file signature.")
            if ext == ".webp" and not (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
                raise FileValidationError("Invalid WEBP file signature.")
            try:
                with Image.open(io.BytesIO(data)) as img:
                    img.verify()
            except Exception as exc:
                raise FileValidationError(f"Corrupted or unreadable image: {exc}") from exc

        elif ext in {".txt", ".csv"}:
            if b"\x00" in data:
                raise FileValidationError("Corrupted text file: null bytes detected.")
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise FileValidationError(f"Invalid UTF-8 encoding in text upload: {exc}") from exc
            if not text.strip():
                raise FileValidationError("Uploaded text file is empty.")
            if SUSPICIOUS_TEXT_RE.search(text):
                raise FileValidationError("Unsafe script content detected in text upload.")

        return safe_name

    def save_upload(
        self,
        filename: str,
        data: bytes,
        declared_mime: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> StoredUpload:
        """Validate and store an uploaded file inside the managed temporary directory."""
        safe_name = self.validate_bytes(filename, data, declared_mime=declared_mime)
        ts = self._now_utc(now)
        ext = Path(safe_name).suffix.lower()
        file_id = uuid.uuid4().hex
        stored_name = f"{file_id}{ext}"
        dest = (self.upload_dir / stored_name).resolve()

        if not dest.is_relative_to(self.upload_dir.resolve()):
            raise FileValidationError("Path traversal blocked.")

        dest.write_bytes(data)
        expires_at = ts + timedelta(hours=self.config.file_retention_hours)
        mime = declared_mime or next(iter(ALLOWED_MIME_BY_EXT.get(ext, {"application/octet-stream"})))

        record = StoredUpload(
            file_id=file_id,
            original_name=safe_name,
            extension=ext,
            mime_type=mime,
            size_bytes=len(data),
            stored_path=dest,
            created_at=ts.isoformat(),
            expires_at=expires_at.isoformat(),
        )
        registry = self._read_json(self.registry_path, {})
        registry[file_id] = record.to_dict()
        self._write_json_atomic(self.registry_path, registry)
        return record

    def mark_in_use(self, file_id: str, in_use: bool) -> None:
        registry = self._read_json(self.registry_path, {})
        if file_id in registry:
            registry[file_id]["in_use"] = in_use
            self._write_json_atomic(self.registry_path, registry)

    def get_file_path(self, file_id: str, now: Optional[datetime] = None) -> Path:
        """Return managed file path if active; reject expired or deleted files."""
        ts = self._now_utc(now)
        registry = self._read_json(self.registry_path, {})
        entry = registry.get(file_id)
        if not entry or entry.get("deleted"):
            raise FileExpiredError(f"Upload '{file_id}' has been deleted or does not exist.")

        expires_at = datetime.fromisoformat(entry["expires_at"])
        if ts >= expires_at:
            raise FileExpiredError(f"Upload '{file_id}' has expired and is no longer accessible.")

        path = Path(entry["stored_path"]).resolve()
        if not path.is_relative_to(self.upload_dir.resolve()) or not path.exists():
            raise FileExpiredError(f"Upload '{file_id}' is no longer available.")
        return path

    def cleanup_expired_files(self, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Automatically delete expired uploads that are not currently being processed."""
        ts = self._now_utc(now)
        registry = self._read_json(self.registry_path, {})
        deleted_ids: List[str] = []
        skipped_in_use: List[str] = []
        base_dir = self.upload_dir.resolve()

        for file_id, entry in registry.items():
            if entry.get("deleted"):
                continue
            expires_at = datetime.fromisoformat(entry["expires_at"])
            if ts < expires_at:
                continue
            if entry.get("in_use"):
                skipped_in_use.append(file_id)
                continue

            target = Path(entry["stored_path"]).resolve()
            if target.is_relative_to(base_dir) and target.exists():
                target.unlink()
            entry["deleted"] = True
            entry["deleted_at"] = ts.isoformat()
            deleted_ids.append(file_id)

        self._write_json_atomic(self.registry_path, registry)
        summary = {
            "timestamp": ts.isoformat(),
            "deleted_count": len(deleted_ids),
            "skipped_in_use_count": len(skipped_in_use),
        }
        logs = self._read_json(self.cleanup_log_path, [])
        logs.append(summary)
        self._write_json_atomic(self.cleanup_log_path, logs[-100:])
        return summary
