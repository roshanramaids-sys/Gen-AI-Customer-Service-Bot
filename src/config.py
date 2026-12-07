"""Centralized configuration for the Customer Service Bot and KB Pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _parse_int_tuple(raw: str, default: Tuple[int, ...]) -> Tuple[int, ...]:
    if not raw or not raw.strip():
        return default
    parts = []
    for item in raw.split(","):
        item = item.strip()
        if item:
            parts.append(int(item))
    return tuple(parts) if parts else default


def _parse_list(raw: str, default: List[str]) -> List[str]:
    if not raw or not raw.strip():
        return list(default)
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


@dataclass
class AppConfig:
    """Runtime configuration loaded from environment variables or overrides."""

    project_root: Path = PROJECT_ROOT
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "local_tfidf"))
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto"))

    kb_source_dir: Path = field(default_factory=lambda: PROJECT_ROOT / os.getenv("KB_SOURCE_DIR", "dataset"))
    kb_versions_dir: Path = field(default_factory=lambda: PROJECT_ROOT / os.getenv("KB_VERSIONS_DIR", "kb_versions"))
    kb_quarantine_dir: Path = field(default_factory=lambda: PROJECT_ROOT / os.getenv("KB_QUARANTINE_DIR", "kb_quarantine"))
    kb_state_dir: Path = field(default_factory=lambda: PROJECT_ROOT / os.getenv("KB_STATE_DIR", "kb_state"))
    eval_dataset_path: Path = field(default_factory=lambda: PROJECT_ROOT / os.getenv("EVAL_DATASET_PATH", "dataset/eval_dataset.json"))

    max_document_size_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_DOCUMENT_SIZE_BYTES", str(5 * 1024 * 1024))))
    allowed_extensions: List[str] = field(
        default_factory=lambda: _parse_list(os.getenv("ALLOWED_EXTENSIONS", ".csv,.txt,.md,.json"), [".csv", ".txt", ".md", ".json"])
    )

    min_retrieval_accuracy: float = field(default_factory=lambda: float(os.getenv("MIN_RETRIEVAL_ACCURACY", "0.60")))
    min_answer_accuracy: float = field(default_factory=lambda: float(os.getenv("MIN_ANSWER_ACCURACY", "0.50")))
    min_grounding_score: float = field(default_factory=lambda: float(os.getenv("MIN_GROUNDING_SCORE", "0.60")))
    max_accuracy_regression: float = field(default_factory=lambda: float(os.getenv("MAX_ACCURACY_REGRESSION", "0.05")))
    max_grounding_regression: float = field(default_factory=lambda: float(os.getenv("MAX_GROUNDING_REGRESSION", "0.05")))
    low_confidence_threshold: float = field(default_factory=lambda: float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.45")))

    update_schedule_time: str = field(default_factory=lambda: os.getenv("UPDATE_SCHEDULE_TIME", "02:00"))
    update_timezone: str = field(default_factory=lambda: os.getenv("UPDATE_TIMEZONE", "UTC"))
    maintenance_window_start: str = field(default_factory=lambda: os.getenv("MAINTENANCE_WINDOW_START", "01:00"))
    maintenance_window_end: str = field(default_factory=lambda: os.getenv("MAINTENANCE_WINDOW_END", "05:00"))

    retry_intervals_minutes: Tuple[int, ...] = field(
        default_factory=lambda: _parse_int_tuple(os.getenv("RETRY_INTERVALS_MINUTES", "15,30,60"), (15, 30, 60))
    )
    post_activation_monitor_minutes: int = field(
        default_factory=lambda: int(os.getenv("POST_ACTIVATION_MONITOR_MINUTES", "5"))
    )

    auth_secret_key: str = field(default_factory=lambda: os.getenv("AUTH_SECRET_KEY", "dev-local-ephemeral-secret"))
    mask_sensitive_data: bool = field(default_factory=lambda: os.getenv("MASK_SENSITIVE_DATA", "true").lower() == "true")
    custom_mask_patterns: List[str] = field(
        default_factory=lambda: [p.strip() for p in os.getenv("CUSTOM_MASK_PATTERNS", "").split("||") if p.strip()]
    )

    # Task 2 — Customer Upload & Multimodal Processing
    upload_allowed_extensions: List[str] = field(
        default_factory=lambda: _parse_list(
            os.getenv("UPLOAD_ALLOWED_EXTENSIONS", ".pdf,.png,.jpg,.jpeg,.webp,.txt,.csv"),
            [".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt", ".csv"],
        )
    )
    max_upload_size_bytes: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_BYTES", str(10 * 1024 * 1024)))
    )
    file_retention_hours: float = field(
        default_factory=lambda: float(os.getenv("FILE_RETENTION_HOURS", "24"))
    )
    temp_upload_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("TEMP_UPLOAD_DIR", "temporary/uploads")
    )
    background_processing_enabled: bool = field(
        default_factory=lambda: os.getenv("BACKGROUND_PROCESSING_ENABLED", "true").lower() == "true"
    )
    processing_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("PROCESSING_TIMEOUT_SECONDS", "30"))
    )
    ocr_enabled: bool = field(
        default_factory=lambda: os.getenv("OCR_ENABLED", "true").lower() == "true"
    )
    gemini_multimodal_enabled: bool = field(
        default_factory=lambda: os.getenv("GEMINI_MULTIMODAL_ENABLED", "true").lower() == "true"
    )

    # Task 3 — Ticket Management, SLA & Automated Routing
    ticket_db_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("TICKET_DB_PATH", "kb_state/tickets.db")
    )
    ticket_settings_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("TICKET_SETTINGS_PATH", "kb_state/ticket_settings.json")
    )
    sla_timezone: str = field(default_factory=lambda: os.getenv("SLA_TIMEZONE", "UTC"))
    sla_warning_percent: float = field(default_factory=lambda: float(os.getenv("SLA_WARNING_PERCENT", "0.75")))
    business_hours_start: str = field(default_factory=lambda: os.getenv("BUSINESS_HOURS_START", "09:00"))
    business_hours_end: str = field(default_factory=lambda: os.getenv("BUSINESS_HOURS_END", "17:00"))
    duplicate_similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("DUPLICATE_SIMILARITY_THRESHOLD", "0.60"))
    )

    # Task 4 — Secure, Metadata-Aware, Versioned RAG Knowledge Assistant
    rag_enabled: bool = field(default_factory=lambda: os.getenv("RAG_ENABLED", "true").lower() == "true")
    rag_top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "5")))
    rag_min_relevance_score: float = field(
        default_factory=lambda: float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.12"))
    )
    rag_min_grounding_score: float = field(
        default_factory=lambda: float(os.getenv("RAG_MIN_GROUNDING_SCORE", "0.45"))
    )
    rag_require_citations: bool = field(
        default_factory=lambda: os.getenv("RAG_REQUIRE_CITATIONS", "true").lower() == "true"
    )
    rag_temporal_filter_enabled: bool = field(
        default_factory=lambda: os.getenv("RAG_TEMPORAL_FILTER_ENABLED", "true").lower() == "true"
    )
    rag_authorization_filter_enabled: bool = field(
        default_factory=lambda: os.getenv("RAG_AUTHORIZATION_FILTER_ENABLED", "true").lower() == "true"
    )
    rag_policy_conflict_mode: str = field(
        default_factory=lambda: os.getenv("RAG_POLICY_CONFLICT_MODE", "strict")
    )
    rag_allow_undated_documents: bool = field(
        default_factory=lambda: os.getenv("RAG_ALLOW_UNDATED_DOCUMENTS", "false").lower() == "true"
    )
    rag_default_region: str = field(default_factory=lambda: os.getenv("RAG_DEFAULT_REGION", "global"))

    # Task 5 — Multilingual Sentiment Analysis & Intelligent Escalation
    sentiment_enabled: bool = field(
        default_factory=lambda: os.getenv("SENTIMENT_ENABLED", "true").lower() == "true"
    )
    sentiment_min_confidence: float = field(
        default_factory=lambda: float(os.getenv("SENTIMENT_MIN_CONFIDENCE", "0.55"))
    )
    repeated_negative_threshold: int = field(
        default_factory=lambda: int(os.getenv("REPEATED_NEGATIVE_THRESHOLD", "3"))
    )
    unresolved_negative_escalation_minutes: int = field(
        default_factory=lambda: int(os.getenv("UNRESOLVED_NEGATIVE_ESCALATION_MINUTES", "15"))
    )
    on_call_queue: str = field(
        default_factory=lambda: os.getenv("ON_CALL_QUEUE", "on_call_escalation_queue")
    )
    normal_complaint_queue: str = field(
        default_factory=lambda: os.getenv("NORMAL_COMPLAINT_QUEUE", "normal_support_queue")
    )
    urgent_complaint_queue: str = field(
        default_factory=lambda: os.getenv("URGENT_COMPLAINT_QUEUE", "urgent_support_queue")
    )

    # Task 6 — Multilingual Conversation, Context Management & Session Isolation
    supported_languages: List[str] = field(
        default_factory=lambda: _parse_list(
            os.getenv("SUPPORTED_LANGUAGES", "en,ta,ta-latn,hi,hi-latn,es,fr"),
            ["en", "ta", "ta-latn", "hi", "hi-latn", "es", "fr"],
        )
    )
    language_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("LANGUAGE_CONFIDENCE_THRESHOLD", "0.55"))
    )
    intent_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.55"))
    )
    entity_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("ENTITY_CONFIDENCE_THRESHOLD", "0.60"))
    )
    context_window_messages: int = field(
        default_factory=lambda: max(10, int(os.getenv("CONTEXT_WINDOW_MESSAGES", "10")))
    )
    session_inactivity_timeout_minutes: int = field(
        default_factory=lambda: int(os.getenv("SESSION_INACTIVITY_TIMEOUT_MINUTES", "30"))
    )
    summary_restoration_hours: int = field(
        default_factory=lambda: int(os.getenv("SUMMARY_RESTORATION_HOURS", "24"))
    )

    def ensure_directories(self) -> None:
        """Create required operational directories if they do not exist."""
        self.kb_source_dir.mkdir(parents=True, exist_ok=True)
        self.kb_versions_dir.mkdir(parents=True, exist_ok=True)
        self.kb_quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.kb_state_dir.mkdir(parents=True, exist_ok=True)
        self.temp_upload_dir.mkdir(parents=True, exist_ok=True)
