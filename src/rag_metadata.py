"""Metadata schema, validation, temporal rules, and chunking for Task 4 RAG."""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import yaml

REQUIRED_METADATA_FIELDS = (
    "document_id",
    "document_version",
    "document_title",
    "document_type",
    "product",
    "region",
    "access_level",
    "effective_date",
    "expiry_date",
    "source_file",
    "source_location",
    "ingestion_timestamp",
    "content_hash",
    "policy_status",
)

ACCESS_LEVEL_RANK: Dict[str, int] = {
    "public": 0,
    "viewer": 1,
    "customer": 1,
    "contributor": 2,
    "internal": 2,
    "operator": 3,
    "restricted": 3,
    "admin": 4,
    "confidential": 4,
}

ROLE_MAX_ACCESS_RANK: Dict[str, int] = {
    "public": 0,
    "viewer": 1,
    "contributor": 2,
    "operator": 3,
    "admin": 4,
}

VALID_POLICY_STATUSES = {"active", "draft", "inactive", "revoked", "superseded"}
VALID_DOCUMENT_TYPES = {
    "faq",
    "policy",
    "product_doc",
    "manual",
    "troubleshooting",
    "procedure",
    "guide",
}


def parse_utc_date(raw: Any) -> Optional[date]:
    """Parse an ISO date or datetime string into a UTC calendar date."""
    if raw is None or raw == "" or str(raw).lower() in {"none", "null"}:
        return None
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).date()
    s = str(raw).strip()
    if len(s) == 10:
        return date.fromisoformat(s)
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).date()


def is_temporally_valid(
    meta: Dict[str, Any],
    target_date: date,
    is_historical: bool = False,
) -> bool:
    """Check inclusive validity interval: effective_date <= target_date <= expiry_date."""
    status = str(meta.get("policy_status", "")).lower()
    if is_historical:
        # Historical queries may inspect active or superseded policies that were effective on target_date,
        # but never draft, inactive, or revoked policies.
        if status not in {"active", "superseded"}:
            return False
    else:
        if status != "active":
            return False

    try:
        eff = parse_utc_date(meta.get("effective_date"))
        exp = parse_utc_date(meta.get("expiry_date"))
    except Exception:
        return False

    if eff is None:
        return False
    if target_date < eff:
        return False
    if exp is not None and target_date > exp:
        return False
    return True


def is_authorized_for_role(meta: Dict[str, Any], user_role: str) -> bool:
    """Return True iff user_role's rank >= document's access_level rank."""
    doc_level = str(meta.get("access_level", "confidential")).lower()
    doc_rank = ACCESS_LEVEL_RANK.get(doc_level, 99)
    user_rank = ROLE_MAX_ACCESS_RANK.get(user_role.lower(), 0)
    return user_rank >= doc_rank


def validate_document_metadata(
    meta: Dict[str, Any],
    allow_undated: bool = False,
) -> List[str]:
    """Validate required 14-field metadata schema. Returns list of validation errors."""
    errors: List[str] = []

    for field in (
        "document_id",
        "document_version",
        "document_title",
        "document_type",
        "product",
        "region",
        "access_level",
        "source_file",
        "source_location",
        "ingestion_timestamp",
        "content_hash",
        "policy_status",
    ):
        val = meta.get(field)
        if val is None or not str(val).strip():
            errors.append(f"Missing required metadata field '{field}'")

    doc_type = str(meta.get("document_type", "")).lower()
    if doc_type and doc_type not in VALID_DOCUMENT_TYPES:
        errors.append(f"Invalid document_type '{doc_type}'")

    access_level = str(meta.get("access_level", "")).lower()
    if access_level and access_level not in ACCESS_LEVEL_RANK:
        errors.append(f"Invalid access_level '{access_level}'")

    status = str(meta.get("policy_status", "")).lower()
    if status and status not in VALID_POLICY_STATUSES:
        errors.append(f"Invalid policy_status '{status}'")

    eff_raw = meta.get("effective_date")
    exp_raw = meta.get("expiry_date")
    eff_d: Optional[date] = None
    exp_d: Optional[date] = None

    if eff_raw in (None, "", "null"):
        if not allow_undated:
            errors.append("Missing required metadata field 'effective_date'")
    else:
        try:
            eff_d = parse_utc_date(eff_raw)
        except Exception:
            errors.append(f"Invalid effective_date '{eff_raw}'")

    if exp_raw not in (None, "", "null"):
        try:
            exp_d = parse_utc_date(exp_raw)
        except Exception:
            errors.append(f"Invalid expiry_date '{exp_raw}'")

    if eff_d is not None and exp_d is not None and exp_d < eff_d:
        errors.append(f"expiry_date ({exp_d}) precedes effective_date ({eff_d})")

    return errors


def parse_frontmatter(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Extract YAML frontmatter (`--- ... ---`) if present, returning (metadata_dict, body)."""
    if not text.lstrip().startswith("---"):
        return None, text
    match = re.match(r"^\s*---\s*\n(.*?)\n---\s*\n(.*)$", text, re.DOTALL)
    if not match:
        return None, text
    try:
        parsed = yaml.safe_load(match.group(1))
        if isinstance(parsed, dict):
            return parsed, match.group(2).strip()
    except Exception:
        pass
    return None, text


def chunk_text_with_metadata(
    body: str,
    base_metadata: Dict[str, Any],
    max_chars: int = 800,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Split document body into section/paragraph chunks preserving all 14 metadata fields."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    if not paragraphs:
        return []

    chunks: List[Tuple[str, Dict[str, Any]]] = []
    buffer: List[str] = []
    cur_len = 0
    chunk_idx = 0

    for para in paragraphs:
        if buffer and (cur_len + len(para) > max_chars):
            chunk_text = "\n\n".join(buffer)
            meta = dict(base_metadata)
            meta["source_location"] = f"{base_metadata.get('source_location', 'body')}#chunk-{chunk_idx}"
            meta["record_hash"] = hashlib.sha256(
                f"{meta['content_hash']}:{chunk_idx}:{chunk_text}".encode("utf-8")
            ).hexdigest()
            chunks.append((chunk_text, meta))
            chunk_idx += 1
            buffer = [para]
            cur_len = len(para)
        else:
            buffer.append(para)
            cur_len += len(para) + 2

    if buffer:
        chunk_text = "\n\n".join(buffer)
        meta = dict(base_metadata)
        meta["source_location"] = f"{base_metadata.get('source_location', 'body')}#chunk-{chunk_idx}"
        meta["record_hash"] = hashlib.sha256(
            f"{meta['content_hash']}:{chunk_idx}:{chunk_text}".encode("utf-8")
        ).hexdigest()
        chunks.append((chunk_text, meta))

    return chunks
