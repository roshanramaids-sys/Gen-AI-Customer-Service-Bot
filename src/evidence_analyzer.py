"""Evidence extraction, customer-message comparison, and conflict detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config import AppConfig
from src.multimodal import DocumentExtractor, ExtractedDocumentContent, GeminiMultimodalClient, GeminiResponse
from src.security import SensitiveDataMasker
from src.upload_manager import SecureUploadManager

FIELD_NAMES = (
    "order_id",
    "invoice_number",
    "date",
    "product_name",
    "product_id",
    "total_amount",
    "tax_amount",
    "error_code",
    "error_message",
)


def _extract_fields_regex(text: str) -> Dict[str, Optional[str]]:
    fields: Dict[str, Optional[str]] = {k: None for k in FIELD_NAMES}
    if not text:
        return fields

    order_m = re.search(
        r"(?i)\b(?:order\s*(?:id|no|number|#)\s*[:#-]?\s*([A-Z0-9-]{3,24})|\b(ORD-[A-Z0-9-]{2,20}))\b",
        text,
    )
    if order_m:
        fields["order_id"] = (order_m.group(1) or order_m.group(2) or "").strip()

    inv_m = re.search(
        r"(?i)\b(?:invoice\s*(?:no|number|id|#)\s*[:#-]?\s*([A-Z0-9-]{3,24})|\b(INV-[A-Z0-9-]{2,20}))\b",
        text,
    )
    if inv_m:
        fields["invoice_number"] = (inv_m.group(1) or inv_m.group(2) or "").strip()

    date_m = re.search(
        r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
        text,
        re.IGNORECASE,
    )
    if date_m:
        fields["date"] = date_m.group(1).strip()

    total_m = re.search(
        r"(?i)\b(?:total(?:\s+amount)?|grand\s+total|amount\s+paid|invoice\s+total|paid)\s*[:=]?\s*([$€£₹]?\s?\d[\d,]*(?:\.\d{1,2})?)",
        text,
    )
    if not total_m:
        total_m = re.search(r"([$€£₹]\s?\d[\d,]*(?:\.\d{1,2})?)", text)
    if total_m:
        fields["total_amount"] = total_m.group(1).replace(" ", "").strip()

    tax_m = re.search(
        r"(?i)\b(?:tax|gst|vat)\s*[:=]?\s*([$€£₹]?\s?\d[\d,]*(?:\.\d{1,2})?)",
        text,
    )
    if tax_m:
        fields["tax_amount"] = tax_m.group(1).replace(" ", "").strip()

    pid_m = re.search(
        r"(?i)\b(?:product\s*id|sku)\s*[:#-]?\s*([A-Z0-9-]{3,24})|\b((?:SKU|PROD)-[A-Z0-9-]{2,20})\b",
        text,
    )
    if pid_m:
        fields["product_id"] = (pid_m.group(1) or pid_m.group(2) or "").strip()

    pname_m = re.search(r"(?im)^\s*(?:product|item|course)\s*[:=-]\s*(.+)$", text)
    if pname_m:
        fields["product_name"] = pname_m.group(1).strip()[:80]

    err_code_m = re.search(
        r"(?i)\b(?:error\s*code|status\s*code)\s*[:#-]?\s*([A-Z0-9_-]{3,20})|\b(ERR[_-]\d{2,6}|HTTP\s*\d{3})\b",
        text,
    )
    if err_code_m:
        fields["error_code"] = (err_code_m.group(1) or err_code_m.group(2) or "").strip()

    err_msg_m = re.search(r"(?im)^\s*(?:error(?:\s+message)?)\s*[:=-]\s*(.+)$", text)
    if err_msg_m:
        fields["error_message"] = err_msg_m.group(1).strip()[:160]

    return fields


def _normalize_value(key: str, val: Optional[str]) -> str:
    if val is None:
        return ""
    s = str(val).strip().lower()
    if key in {"total_amount", "tax_amount"}:
        s = re.sub(r"[^0-9.]", "", s)
        try:
            return f"{float(s):.2f}"
        except ValueError:
            return s
    return re.sub(r"\s+", " ", s)


@dataclass
class FileEvidenceResult:
    file_id: str
    filename: str
    extracted_fields: Dict[str, Any]
    confidence: Optional[float]
    ocr_used: bool
    scanned_pdf_fallback: bool
    low_resolution: bool
    is_blurred: bool
    injection_detected: bool
    quality_notes: List[str]
    gemini_status: str
    gemini_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_id": self.file_id,
            "filename": self.filename,
            "extracted_fields": self.extracted_fields,
            "confidence": self.confidence,
            "ocr_used": self.ocr_used,
            "scanned_pdf_fallback": self.scanned_pdf_fallback,
            "low_resolution": self.low_resolution,
            "is_blurred": self.is_blurred,
            "injection_detected": self.injection_detected,
            "quality_notes": self.quality_notes,
            "gemini_status": self.gemini_status,
            "gemini_error": self.gemini_error,
        }


@dataclass
class EvidenceAnalysisReport:
    response_text: str
    matching_fields: Dict[str, Any] = field(default_factory=dict)
    conflicting_fields: List[Dict[str, Any]] = field(default_factory=list)
    missing_or_uncertain_fields: List[str] = field(default_factory=list)
    cross_file_conflicts: List[Dict[str, Any]] = field(default_factory=list)
    unrelated_evidence: bool = False
    clarification_required: bool = False
    file_results: List[FileEvidenceResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response_text": self.response_text,
            "matching_fields": self.matching_fields,
            "conflicting_fields": self.conflicting_fields,
            "missing_or_uncertain_fields": self.missing_or_uncertain_fields,
            "cross_file_conflicts": self.cross_file_conflicts,
            "unrelated_evidence": self.unrelated_evidence,
            "clarification_required": self.clarification_required,
            "file_results": [f.to_dict() for f in self.file_results],
        }


class EvidenceAnalyzer:
    """Orchestrates extraction, Gemini multimodal analysis, and conflict detection."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        upload_manager: Optional[SecureUploadManager] = None,
        extractor: Optional[DocumentExtractor] = None,
        gemini_client: Optional[GeminiMultimodalClient] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.upload_manager = upload_manager or SecureUploadManager(self.config)
        self.extractor = extractor or DocumentExtractor(self.config)
        self.gemini_client = gemini_client or GeminiMultimodalClient(self.config)
        self.masker = SensitiveDataMasker(
            enabled=self.config.mask_sensitive_data,
            custom_patterns=self.config.custom_mask_patterns,
        )

    def analyze_uploads(
        self,
        customer_message: str,
        file_ids: List[str],
    ) -> EvidenceAnalysisReport:
        claimed = _extract_fields_regex(customer_message)
        file_results: List[FileEvidenceResult] = []
        merged_evidence: Dict[str, Any] = {k: None for k in FIELD_NAMES}
        field_sources: Dict[str, List[Tuple[str, Any]]] = {k: [] for k in FIELD_NAMES}

        for fid in file_ids:
            self.upload_manager.mark_in_use(fid, True)
            try:
                path = self.upload_manager.get_file_path(fid)
                registry = self.upload_manager._read_json(self.upload_manager.registry_path, {})
                entry = registry.get(fid, {})
                orig_name = entry.get("original_name", path.name)
                mime_type = entry.get("mime_type", "application/octet-stream")

                doc: ExtractedDocumentContent = self.extractor.extract(path, mime_type, orig_name)
                file_bytes = path.read_bytes()
                regex_fields = _extract_fields_regex(doc.sanitized_text)

                gem_resp: GeminiResponse = self.gemini_client.analyze(
                    customer_message=customer_message,
                    doc=doc,
                    file_bytes=file_bytes,
                )

                combined_fields: Dict[str, Any] = dict(regex_fields)
                if gem_resp.success:
                    for key in FIELD_NAMES:
                        gval = gem_resp.extracted_fields.get(key)
                        if gval not in (None, "", "null"):
                            combined_fields[key] = gval

                for key in FIELD_NAMES:
                    val = combined_fields.get(key)
                    if val not in (None, ""):
                        field_sources[key].append((orig_name, val))
                        if merged_evidence[key] is None:
                            merged_evidence[key] = val

                confidence = gem_resp.confidence
                if confidence is None and any(combined_fields.values()):
                    confidence = 0.85 if not (doc.is_blurred or doc.low_resolution) else 0.35

                file_results.append(
                    FileEvidenceResult(
                        file_id=fid,
                        filename=orig_name,
                        extracted_fields=self.masker.mask_dict(combined_fields),
                        confidence=confidence,
                        ocr_used=doc.ocr_used,
                        scanned_pdf_fallback=doc.scanned_pdf_fallback,
                        low_resolution=doc.low_resolution,
                        is_blurred=doc.is_blurred,
                        injection_detected=doc.injection_detected,
                        quality_notes=doc.quality_notes,
                        gemini_status="ok" if gem_resp.success else (gem_resp.error_type or "failed"),
                        gemini_error=gem_resp.safe_message if not gem_resp.success else None,
                    )
                )
            finally:
                self.upload_manager.mark_in_use(fid, False)

        matching: Dict[str, Any] = {}
        conflicts: List[Dict[str, Any]] = []
        cross_conflicts: List[Dict[str, Any]] = []
        missing_or_uncertain: List[str] = []

        # Cross-file conflict detection
        for key, occurrences in field_sources.items():
            if len(occurrences) > 1:
                norms = {_normalize_value(key, v): (fn, v) for fn, v in occurrences}
                if len(norms) > 1:
                    cross_conflicts.append(
                        {
                            "field": key,
                            "values": [{"file": fn, "value": v} for fn, v in occurrences],
                        }
                    )

        # Customer message vs extracted evidence comparison
        for key in ("order_id", "invoice_number", "date", "product_id", "product_name", "total_amount"):
            cust_val = claimed.get(key)
            ev_val = merged_evidence.get(key)
            if cust_val and ev_val:
                c_norm = _normalize_value(key, cust_val)
                e_norm = _normalize_value(key, ev_val)
                if c_norm == e_norm or (key == "product_name" and (c_norm in e_norm or e_norm in c_norm)):
                    matching[key] = ev_val
                else:
                    conflicts.append(
                        {
                            "field": key,
                            "customer_value": cust_val,
                            "evidence_value": ev_val,
                        }
                    )
            elif ev_val is None:
                missing_or_uncertain.append(key)

        has_quality_issue = any(
            fr.is_blurred or fr.low_resolution or (fr.confidence is not None and fr.confidence < 0.5)
            for fr in file_results
        )

        # Unrelated evidence check: customer provided specific claim or question,
        # no matching fields, and extracted evidence has no overlapping domain tokens
        msg_tokens = {w for w in re.findall(r"[a-z0-9]+", customer_message.lower()) if len(w) > 3}
        ev_tokens = {
            w
            for fr in file_results
            for v in fr.extracted_fields.values()
            if v
            for w in re.findall(r"[a-z0-9]+", str(v).lower())
            if len(w) > 3
        }
        unrelated = bool(file_results) and not matching and not conflicts and bool(msg_tokens) and not (msg_tokens & ev_tokens)

        clarification_required = bool(conflicts or cross_conflicts or has_quality_issue or unrelated)

        # Build grounded response without inventing missing info or overwriting customer statements
        parts: List[str] = []
        if has_quality_issue:
            parts.append(
                "The uploaded image appears blurry or low-resolution, so some details could not be reliably read. "
                "Please upload a clearer, higher-resolution image or another document."
            )
        if conflicts:
            mismatch_desc = "; ".join(
                f"{c['field']} (your message states '{c['customer_value']}', while the evidence shows '{c['evidence_value']}')"
                for c in conflicts
            )
            parts.append(
                f"I found a mismatch between your message and the uploaded evidence: {mismatch_desc}. "
                "Could you please clarify which value is correct?"
            )
        if cross_conflicts:
            cc_desc = "; ".join(
                f"{cc['field']} ({', '.join(f'{v['file']}: {v['value']}' for v in cc['values'])})"
                for cc in cross_conflicts
            )
            parts.append(
                f"The uploaded documents contain conflicting information for: {cc_desc}. "
                "Please confirm which document should be used."
            )
        if unrelated:
            parts.append(
                "The uploaded evidence does not appear to match the order, product, or issue described in your message. "
                "Please verify that you uploaded the correct file."
            )
        if not parts:
            found_summary = ", ".join(f"{k}={v}" for k, v in merged_evidence.items() if v is not None)
            if found_summary:
                parts.append(f"Evidence verified. Extracted details: {found_summary}.")
            else:
                parts.append(
                    "No order ID, invoice number, amount, or error details could be reliably extracted from the uploaded file(s)."
                )

        gemini_errors = [fr.gemini_error for fr in file_results if fr.gemini_error]
        if gemini_errors:
            parts.append(f"Note: Multimodal AI service status — {gemini_errors[0]}")

        response_text = self.masker.mask_text(" ".join(parts))

        return EvidenceAnalysisReport(
            response_text=response_text,
            matching_fields=self.masker.mask_dict(matching),
            conflicting_fields=self.masker.mask_dict(conflicts),
            missing_or_uncertain_fields=missing_or_uncertain,
            cross_file_conflicts=self.masker.mask_dict(cross_conflicts),
            unrelated_evidence=unrelated,
            clarification_required=clarification_required,
            file_results=file_results,
        )
