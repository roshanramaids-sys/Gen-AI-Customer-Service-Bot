"""Multilingual conversation, exact entity preservation, multi-intent, and isolated session manager (Task 6)."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.config import AppConfig
from src.escalation_engine import IntelligentEscalationEngine
from src.security import AccessControlManager, AuthorizationError, PromptInjectionGuard, SensitiveDataMasker
from src.ticket_store import TicketStore

TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]+")
HINDI_RE = re.compile(r"[\u0900-\u097F]+")

LANG_MARKERS: Dict[str, set[str]] = {
    "ta-latn": {"romba", "mosam", "enna", "kasu", "thirumba", "varala", "nandri", "udane", "venum", "pannitanga", "vanakkam", "epdi"},
    "hi-latn": {"namaste", "kya", "mera", "meri", "paise", "nahi", "kab", "kaise", "madad", "dhanyavaad", "abhi", "chahiye", "wapas"},
    "es": {"hola", "gracias", "pedido", "factura", "reembolso", "ayuda", "donde", "cuando", "favor", "problema", "roto", "quiero", "estado"},
    "fr": {"bonjour", "merci", "commande", "facture", "remboursement", "aide", "livraison", "probleme", "casse", "pourquoi", "quand", "statut"},
    "en": {"hello", "hi", "please", "order", "refund", "invoice", "status", "check", "help", "cancel", "damaged", "delivery", "thanks", "what", "when", "my", "the", "is", "do", "you", "can", "have", "does", "are", "for", "provide", "how", "why", "this", "that", "with", "about"},
}

ENTITY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("order_id", re.compile(r"\bORD-[A-Z0-9-]{2,24}\b", re.IGNORECASE)),
    ("invoice_id", re.compile(r"\bINV-[A-Z0-9-]{2,24}\b", re.IGNORECASE)),
    ("product_code", re.compile(r"\b(?:SKU|PROD)-[A-Z0-9-]{2,24}\b", re.IGNORECASE)),
    ("ticket_id", re.compile(r"\bTKT-[A-Z0-9-]{2,24}\b", re.IGNORECASE)),
    ("tracking_number", re.compile(r"\bTRK-[A-Z0-9-]{2,24}\b", re.IGNORECASE)),
    ("date", re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b", re.IGNORECASE)),
    ("time", re.compile(r"\b\d{1,2}:\d{2}(?:\s?(?:AM|PM))?\b", re.IGNORECASE)),
)

SPELLING_MAP: Dict[str, str] = {
    "ordr": "order",
    "odrer": "order",
    "refnd": "refund",
    "refudn": "refund",
    "cancle": "cancel",
    "cnacel": "cancel",
    "helo": "hello",
    "hlp": "help",
    "statuz": "status",
    "staus": "status",
    "invoce": "invoice",
    "delivry": "delivery",
    "damged": "damaged",
    "wrng": "wrong",
    "plz": "please",
    "pls": "please",
}

INTENT_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("order_status", ("status", "where is", "track", "tracking", "estado", "statut", "kaha", "epdi", "நிலை")),
    ("refund_request", ("refund", "money back", "reembolso", "remboursement", "thirumba", "wapas", "பணம்")),
    ("cancel_order", ("cancel", "cancelar", "annuler")),
    ("billing_issue", ("invoice", "charged", "billing", "overcharged", "factura", "facture")),
    ("delivery_issue", ("delivery", "shipping", "late", "delay", "livraison", "envio")),
    ("damaged_product", ("damaged", "broken", "cracked", "roto", "casse")),
    ("technical_support", ("error", "login", "bug", "crash", "password", "help", "ayuda", "aide", "madad", "udane")),
)


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@dataclass
class TurnResult:
    session_id: str
    customer_id: str
    response_text: str
    detected_languages: List[str]
    language_confidence: float
    intents: List[Dict[str, Any]]
    entities: Dict[str, str]
    superseded_entities: List[Dict[str, Any]]
    awaiting_clarification: bool
    clarification_question: Optional[str]
    summary_restored: bool
    session_expired_previous: bool
    context_message_count: int
    summary: str
    sentiment_result: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "customer_id": self.customer_id,
            "response_text": self.response_text,
            "detected_languages": self.detected_languages,
            "language_confidence": self.language_confidence,
            "intents": self.intents,
            "entities": self.entities,
            "superseded_entities": self.superseded_entities,
            "awaiting_clarification": self.awaiting_clarification,
            "clarification_question": self.clarification_question,
            "summary_restored": self.summary_restored,
            "session_expired_previous": self.session_expired_previous,
            "context_message_count": self.context_message_count,
            "summary": self.summary,
            "sentiment_result": self.sentiment_result,
        }


class MultilingualConversationManager:
    """Manages multilingual NLU, entity protection, context/summary, and isolated sessions."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        store: Optional[TicketStore] = None,
        access_control: Optional[AccessControlManager] = None,
        escalation_engine: Optional[IntelligentEscalationEngine] = None,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.store = store or TicketStore(self.config)
        self.access = access_control or AccessControlManager(secret_key=self.config.auth_secret_key)
        self.escalation_engine = escalation_engine or IntelligentEscalationEngine(
            config=self.config,
            store=self.store,
            access_control=self.access,
            clock=clock,
        )
        self.clock = clock or _default_clock
        self.injection_guard = PromptInjectionGuard()
        self.masker = SensitiveDataMasker(
            enabled=self.config.mask_sensitive_data,
            custom_patterns=self.config.custom_mask_patterns,
        )

    def _now_utc(self, now: Optional[datetime] = None) -> datetime:
        return _to_utc(now if now is not None else self.clock())

    def _resolve_auth_subject(self, token: Optional[str], customer_id: str) -> str:
        if token:
            session = self.access.verify_token(token)
            return session.username
        return f"anon:{customer_id}"

    @staticmethod
    def protect_and_extract_entities(text: str) -> Tuple[str, Dict[str, str], Dict[str, str]]:
        """Extract exact entities and replace with placeholders before spelling normalization."""
        entities: Dict[str, str] = {}
        placeholders: Dict[str, str] = {}
        protected = text
        idx = 0

        # Customer name extraction (exact casing preserved)
        name_m = re.search(r"(?i)\b(?:my name is|i am|name[:=])\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", protected)
        if name_m:
            exact_name = name_m.group(1)
            entities["customer_name"] = exact_name
            ph = f"__ENT_{idx}__"
            placeholders[ph] = exact_name
            protected = protected.replace(exact_name, ph, 1)
            idx += 1

        for key, pat in ENTITY_PATTERNS:
            for m in pat.finditer(protected):
                val = m.group(0)
                if key not in entities:
                    entities[key] = val
                ph = f"__ENT_{idx}__"
                placeholders[ph] = val
                protected = protected.replace(val, ph, 1)
                idx += 1

        return protected, entities, placeholders

    @staticmethod
    def normalize_spelling_preserving_entities(protected_text: str, placeholders: Dict[str, str]) -> str:
        """Fix typos and repeated characters only in non-entity tokens."""
        tokens = protected_text.split()
        normalized: List[str] = []
        for tok in tokens:
            if tok.startswith("__ENT_") and tok.endswith("__"):
                normalized.append(tok)
                continue
            # Collapse 3+ repeated letters (e.g., heeeelp -> help)
            clean = re.sub(r"([a-zA-Z])\1{2,}", r"\1", tok)
            low = re.sub(r"[^a-z]", "", clean.lower())
            if low in SPELLING_MAP:
                clean = SPELLING_MAP[low]
            normalized.append(clean)
        restored = " ".join(normalized)
        for ph, orig in placeholders.items():
            restored = restored.replace(ph, orig)
        return restored

    def detect_languages(self, text: str) -> Tuple[List[str], float]:
        """Detect message languages (supporting mixed/code-switched) and calibrated confidence."""
        supported = set(self.config.supported_languages)
        detected: List[str] = []
        scores: Dict[str, float] = {}

        if TAMIL_RE.search(text) and "ta" in supported:
            detected.append("ta")
            scores["ta"] = 0.90
        if HINDI_RE.search(text) and "hi" in supported:
            detected.append("hi")
            scores["hi"] = 0.90

        words = set(re.findall(r"[a-z]+", text.lower()))
        if not words and not detected:
            return ["unknown"], 0.25

        for lang in ("ta-latn", "hi-latn", "es", "fr", "en"):
            if lang not in supported:
                continue
            hits = len(words & LANG_MARKERS[lang])
            if hits > 0:
                if lang not in detected:
                    detected.append(lang)
                scores[lang] = min(0.92, 0.55 + 0.12 * hits)

        # Spanish/French special punctuation/diacritics boost
        if re.search(r"[¿¡ñáéíóú]", text.lower()) and "es" in supported:
            if "es" not in detected:
                detected.append("es")
            scores["es"] = max(scores.get("es", 0.0), 0.82)
        if re.search(r"[çàèêœ]", text.lower()) and "fr" in supported:
            if "fr" not in detected:
                detected.append("fr")
            scores["fr"] = max(scores.get("fr", 0.0), 0.82)

        if not detected:
            return ["unknown"], 0.35

        top_conf = max(scores.values())
        return detected, round(top_conf, 2)

    def detect_intents(self, normalized_text: str) -> Tuple[List[Dict[str, Any]], float]:
        """Detect one or more intents in a message."""
        clauses = [c.strip() for c in re.split(r"(?:\band\s+also\b|\band\b|[.;]+)", normalized_text) if c.strip()]
        intents: List[Dict[str, Any]] = []
        seen_names: set[str] = set()

        for clause in clauses:
            low = clause.lower()
            matched_name = None
            for name, kws in INTENT_RULES:
                if any(kw in low for kw in kws):
                    matched_name = name
                    break
            if matched_name and matched_name not in seen_names:
                seen_names.add(matched_name)
                intents.append(
                    {
                        "intent": matched_name,
                        "clause": clause,
                        "status": "pending",
                        "confidence": 0.82,
                    }
                )

        if not intents:
            # Check if message is meaningful enough to classify or needs clarification
            if len(normalized_text.split()) <= 2:
                return [{"intent": "unclear", "clause": normalized_text, "status": "clarification_required", "confidence": 0.30}], 0.30
            return [{"intent": "general_inquiry", "clause": normalized_text, "status": "answered", "confidence": 0.65}], 0.65

        return intents, max(i["confidence"] for i in intents)

    def _detect_correction(self, text: str) -> bool:
        return bool(
            re.search(
                r"(?i)\b(actually|sorry,?\s*i\s*meant|correction|instead\s+of|not\s+(?:ORD|INV|SKU|TKT)-[A-Z0-9-]+|change\s+to|updated?\s+to)\b",
                text,
            )
        )

    def _build_summary(
        self,
        existing_summary: str,
        older_messages: List[Dict[str, Any]],
        entities: Dict[str, str],
        superseded: List[Dict[str, Any]],
        pending_intents: List[Dict[str, Any]],
    ) -> str:
        parts: List[str] = []
        if older_messages:
            snippets = [f"{m['role']}: {m['content'][:80]}" for m in older_messages[-4:]]
            parts.append("Prior turns: " + " | ".join(snippets))
        elif existing_summary:
            parts.append(existing_summary.split(" | Active entities:")[0])

        if entities:
            ent_str = ", ".join(f"{k}={v}" for k, v in sorted(entities.items()))
            parts.append(f"Active entities: {ent_str}")
        if superseded:
            sup_str = ", ".join(f"{s['field']}:{s['old_value']}->{s['new_value']}" for s in superseded[-3:])
            parts.append(f"Corrections: {sup_str}")
        pending = [i["intent"] for i in pending_intents if i.get("status") != "answered"]
        if pending:
            parts.append(f"Pending intents: {', '.join(pending)}")

        return self.masker.mask_text(" | ".join(parts))[:1200]

    def get_or_resume_session(
        self,
        customer_id: str,
        session_id: Optional[str] = None,
        token: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Tuple[Dict[str, Any], bool, bool]:
        """Load active session, restore summary within 24h, or create fresh session after 24h.

        Returns (session_dict, summary_restored, previous_expired).
        """
        ts = self._now_utc(now)
        auth_subject = self._resolve_auth_subject(token, customer_id)

        existing: Optional[Dict[str, Any]] = None
        if session_id:
            existing = self.store.get_conversation_session(session_id)
            if existing is not None:
                # Strict isolation & authorization check
                if existing["auth_subject"] != auth_subject or existing["customer_id"] != customer_id:
                    raise AuthorizationError("Unauthorized access to another customer's session.")
        else:
            existing = self.store.get_latest_session_for_customer(auth_subject, customer_id)

        sess_timeout = timedelta(minutes=self.config.session_inactivity_timeout_minutes)
        sum_window = timedelta(hours=self.config.summary_restoration_hours)

        if existing is not None:
            sess_exp = _to_utc(datetime.fromisoformat(existing["session_expires_at"]))
            sum_exp = _to_utc(datetime.fromisoformat(existing["summary_expires_at"]))

            # Active iff strictly before session_expires_at (exact 30-min boundary = expired)
            if ts < sess_exp and existing.get("status") == "active":
                return existing, False, False

            # Expired session, but within 24-hour summary restoration window (exact 24h = expired)
            if ts < sum_exp:
                new_sid = f"sess_{uuid.uuid4().hex[:12]}"
                resumed = {
                    "session_id": new_sid,
                    "customer_id": customer_id,
                    "auth_subject": auth_subject,
                    "messages": [],
                    "summary": existing.get("summary", ""),
                    "entities": dict(existing.get("entities", {})),
                    "superseded_entities": list(existing.get("superseded_entities", [])),
                    "detected_languages": list(existing.get("detected_languages", [])),
                    "active_language": existing.get("active_language", "en"),
                    "pending_intents": list(existing.get("pending_intents", [])),
                    "awaiting_clarification": False,
                    "clarification_reason": None,
                    "last_activity_at": ts.isoformat(),
                    "session_expires_at": (ts + sess_timeout).isoformat(),
                    "summary_expires_at": (ts + sess_timeout + sum_window).isoformat(),
                    "status": "active",
                    "created_at": ts.isoformat(),
                    "updated_at": ts.isoformat(),
                }
                existing["status"] = "expired"
                existing["updated_at"] = ts.isoformat()
                self.store.save_conversation_session(existing)
                saved = self.store.save_conversation_session(resumed)
                return saved, bool(saved.get("summary")), True

            # Past 24-hour restoration window -> mark expired and start completely fresh
            existing["status"] = "expired"
            existing["updated_at"] = ts.isoformat()
            self.store.save_conversation_session(existing)
            prev_expired = True
        else:
            prev_expired = False

        fresh_sid = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        fresh = {
            "session_id": fresh_sid,
            "customer_id": customer_id,
            "auth_subject": auth_subject,
            "messages": [],
            "summary": "",
            "entities": {},
            "superseded_entities": [],
            "detected_languages": [],
            "active_language": "en",
            "pending_intents": [],
            "awaiting_clarification": False,
            "clarification_reason": None,
            "last_activity_at": ts.isoformat(),
            "session_expires_at": (ts + sess_timeout).isoformat(),
            "summary_expires_at": (ts + sess_timeout + sum_window).isoformat(),
            "status": "active",
            "created_at": ts.isoformat(),
            "updated_at": ts.isoformat(),
        }
        return self.store.save_conversation_session(fresh), False, prev_expired

    def process_turn(
        self,
        customer_id: str,
        message: str,
        session_id: Optional[str] = None,
        token: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> TurnResult:
        """Process a customer message with entity protection, NLU, context window, and Task 5 integration."""
        ts = self._now_utc(now)
        session, summary_restored, prev_expired = self.get_or_resume_session(
            customer_id=customer_id,
            session_id=session_id,
            token=token,
            now=ts,
        )

        safe_msg = self.injection_guard.scan_and_sanitize(message).sanitized_text
        protected_text, extracted_entities, placeholders = self.protect_and_extract_entities(safe_msg)
        normalized_text = self.normalize_spelling_preserving_entities(protected_text, placeholders)

        langs, lang_conf = self.detect_languages(normalized_text)
        intents, intent_conf = self.detect_intents(normalized_text)

        # Update active entities & track explicit corrections
        is_correction = self._detect_correction(normalized_text)
        entities = dict(session.get("entities", {}))
        superseded = list(session.get("superseded_entities", []))
        for k, v in extracted_entities.items():
            if k in entities and entities[k] != v:
                if is_correction or k in {"order_id", "invoice_id", "date", "product_code"}:
                    superseded.append(
                        {
                            "field": k,
                            "old_value": entities[k],
                            "new_value": v,
                            "timestamp": ts.isoformat(),
                        }
                    )
            entities[k] = v

        # Confidence & clarification gate
        awaiting_clarification = False
        clarification_q: Optional[str] = None
        if lang_conf < self.config.language_confidence_threshold:
            awaiting_clarification = True
            clarification_q = "Could you please clarify your message or preferred language?"
        elif intent_conf < self.config.intent_confidence_threshold:
            awaiting_clarification = True
            clarification_q = "Could you clarify what action you would like help with?"

        # Append user turn & integrate Task 5 sentiment/escalation
        messages = list(session.get("messages", []))
        messages.append({"role": "customer", "content": self.masker.mask_text(safe_msg), "timestamp": ts.isoformat()})

        sent_out = self.escalation_engine.process_conversation_message(
            conversation_id=session["session_id"],
            message=safe_msg,
            now=ts,
        )

        # Track intents & generate response
        if awaiting_clarification:
            response_text = clarification_q or "Please clarify your request."
            pending_intents = intents
        else:
            for idx, it in enumerate(intents):
                it["status"] = "answered" if idx == 0 else "pending"
            pending_intents = intents
            primary = intents[0]["intent"]
            ent_summary = ", ".join(f"{k}: {v}" for k, v in entities.items())
            secondary = [i["intent"] for i in intents[1:]]
            response_text = f"Processed {primary}" + (f" ({ent_summary})" if ent_summary else "") + "."
            if secondary:
                response_text += f" Also queued secondary request(s): {', '.join(secondary)}."

        messages.append({"role": "assistant", "content": self.masker.mask_text(response_text), "timestamp": ts.isoformat()})

        # Enforce bounded context window (minimum 10 messages) & summarize older turns
        window = max(10, self.config.context_window_messages)
        older: List[Dict[str, Any]] = []
        if len(messages) > window:
            older = messages[:-window]
            messages = messages[-window:]

        summary = self._build_summary(
            session.get("summary", ""),
            older,
            entities,
            superseded,
            pending_intents,
        )

        # Update conversation-level languages (allow switching mid-conversation)
        conv_langs = list(dict.fromkeys(list(session.get("detected_languages", [])) + [l for l in langs if l != "unknown"]))
        active_lang = langs[0] if langs and langs[0] != "unknown" else session.get("active_language", "en")

        sess_timeout = timedelta(minutes=self.config.session_inactivity_timeout_minutes)
        sum_window = timedelta(hours=self.config.summary_restoration_hours)

        session.update(
            {
                "messages": messages,
                "summary": summary,
                "entities": entities,
                "superseded_entities": superseded,
                "detected_languages": conv_langs,
                "active_language": active_lang,
                "pending_intents": pending_intents,
                "awaiting_clarification": awaiting_clarification,
                "clarification_reason": clarification_q,
                "last_activity_at": ts.isoformat(),
                "session_expires_at": (ts + sess_timeout).isoformat(),
                "summary_expires_at": (ts + sess_timeout + sum_window).isoformat(),
                "updated_at": ts.isoformat(),
            }
        )
        self.store.save_conversation_session(session)

        return TurnResult(
            session_id=session["session_id"],
            customer_id=customer_id,
            response_text=response_text,
            detected_languages=langs,
            language_confidence=lang_conf,
            intents=pending_intents,
            entities=entities,
            superseded_entities=superseded,
            awaiting_clarification=awaiting_clarification,
            clarification_question=clarification_q,
            summary_restored=summary_restored,
            session_expired_previous=prev_expired,
            context_message_count=len(messages),
            summary=summary,
            sentiment_result=sent_out["analysis"],
        )
