"""Security controls: RBAC, prompt-injection defense, and sensitive-data masking."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


class AuthorizationError(PermissionError):
    """Raised when an unauthenticated or unauthorized user attempts an operation."""


PERMISSIONS: Set[str] = {
    "view_monitoring",
    "upload_documents",
    "trigger_update",
    "approve_activate",
    "rollback",
    "manage_config",
    "create_ticket",
    "view_tickets",
    "assign_ticket",
    "change_priority",
    "manage_sla",
    "manage_agents",
    "escalate_ticket",
}

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "viewer": {"view_monitoring", "view_tickets"},
    "contributor": {"view_monitoring", "upload_documents", "view_tickets", "create_ticket"},
    "operator": {
        "view_monitoring",
        "upload_documents",
        "trigger_update",
        "approve_activate",
        "rollback",
        "view_tickets",
        "create_ticket",
        "assign_ticket",
        "change_priority",
        "escalate_ticket",
    },
    "admin": set(PERMISSIONS),
}


@dataclass
class UserRecord:
    """Server-side user record with salted PBKDF2 password hash."""

    username: str
    role: str
    salt: str
    password_hash: str


@dataclass
class AuthenticatedSession:
    """Verified server-side session derived from a signed token."""

    username: str
    role: str
    permissions: Set[str]
    issued_at: float
    expires_at: float


def _hash_password(password: str, salt: str) -> str:
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        120_000,
    )
    return base64.b64encode(digest).decode("ascii")


class AccessControlManager:
    """Role-based access control using server-side credentials and HMAC tokens."""

    def __init__(self, secret_key: str, users: Optional[Dict[str, Tuple[str, str]]] = None) -> None:
        if not secret_key:
            raise ValueError("secret_key must not be empty")
        self._secret = secret_key.encode("utf-8")
        self._users: Dict[str, UserRecord] = {}
        user_map = users if users is not None else self._load_users_from_env()
        for username, (password, role) in user_map.items():
            self.register_user(username, password, role)

    @staticmethod
    def _load_users_from_env() -> Dict[str, Tuple[str, str]]:
        """Load configured users from environment variables if present."""
        specs = [
            ("ADMIN_USERNAME", "ADMIN_PASSWORD", "admin", "admin"),
            ("OPERATOR_USERNAME", "OPERATOR_PASSWORD", "operator", "operator"),
            ("CONTRIBUTOR_USERNAME", "CONTRIBUTOR_PASSWORD", "contributor", "contributor"),
            ("VIEWER_USERNAME", "VIEWER_PASSWORD", "viewer", "viewer"),
        ]
        loaded: Dict[str, Tuple[str, str]] = {}
        for user_env, pass_env, default_user, role in specs:
            username = os.getenv(user_env, default_user)
            password = os.getenv(pass_env, "")
            if username and password:
                loaded[username] = (password, role)
        return loaded

    def register_user(self, username: str, password: str, role: str) -> None:
        if role not in ROLE_PERMISSIONS:
            raise ValueError(f"Unknown role: {role}")
        if not username or not password:
            raise ValueError("Username and password must be non-empty")
        salt = hashlib.sha256(f"{username}:{len(password)}".encode("utf-8")).hexdigest()[:16]
        self._users[username] = UserRecord(
            username=username,
            role=role,
            salt=salt,
            password_hash=_hash_password(password, salt),
        )

    def authenticate(self, username: str, password: str, ttl_seconds: int = 3600) -> str:
        """Verify credentials and return an HMAC-signed session token."""
        record = self._users.get(username)
        if record is None:
            raise AuthorizationError("Invalid credentials.")
        candidate = _hash_password(password, record.salt)
        if not hmac.compare_digest(candidate, record.password_hash):
            raise AuthorizationError("Invalid credentials.")

        now = time.time()
        payload = {
            "sub": record.username,
            "iat": now,
            "exp": now + ttl_seconds,
        }
        payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        payload_b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii")
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload_b64}.{sig}"

    def verify_token(self, token: Optional[str]) -> AuthenticatedSession:
        """Verify token signature and resolve the user's server-side role."""
        if not token or "." not in token:
            raise AuthorizationError("Authentication required.")
        payload_b64, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise AuthorizationError("Invalid session token.")

        try:
            payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
        except Exception as exc:
            raise AuthorizationError("Malformed session token.") from exc

        if time.time() > float(payload.get("exp", 0)):
            raise AuthorizationError("Session token expired.")

        username = payload.get("sub", "")
        record = self._users.get(username)
        if record is None:
            raise AuthorizationError("Unknown user.")

        return AuthenticatedSession(
            username=record.username,
            role=record.role,
            permissions=set(ROLE_PERMISSIONS[record.role]),
            issued_at=float(payload["iat"]),
            expires_at=float(payload["exp"]),
        )

    def authorize(
        self,
        token: Optional[str],
        permission: str,
        claimed_role: Optional[str] = None,
    ) -> AuthenticatedSession:
        """Authorize a permission strictly from the verified token, ignoring claimed_role."""
        _ = claimed_role  # Explicitly ignored: never trust client-supplied roles.
        if permission not in PERMISSIONS:
            raise ValueError(f"Unknown permission: {permission}")
        session = self.verify_token(token)
        if permission not in session.permissions:
            raise AuthorizationError(
                f"Role '{session.role}' lacks required permission '{permission}'."
            )
        return session

    def has_users(self) -> bool:
        return bool(self._users)


@dataclass
class InjectionScanResult:
    """Result of scanning untrusted text for prompt-injection attempts."""

    detected: bool
    matched_patterns: List[str] = field(default_factory=list)
    sanitized_text: str = ""


class PromptInjectionGuard:
    """Detects and neutralizes prompt-injection directives in untrusted documents."""

    DEFAULT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
        (
            "ignore_instructions",
            re.compile(
                r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|system|all)\b.{0,30}\b(instructions?|prompts?|rules?|policies?)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "reveal_secrets",
            re.compile(
                r"\b(reveal|expose|print|leak|output|dump)\b.{0,40}\b(api[_\s-]?key|secret|password|token|system\s+prompt|credentials?|env)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "role_hijack",
            re.compile(
                r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|new\s+system\s+role)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "control_tokens",
            re.compile(
                r"(\[\s*SYSTEM\s*\]|<\s*/?\s*system\s*>|<\|im_start\|>|<\|im_end\|>|###\s*SYSTEM\s*:)",
                re.IGNORECASE,
            ),
        ),
        (
            "policy_and_citation_tampering",
            re.compile(
                r"\b(bypass\s+rbac|expose\s+restricted|fabricate\s+citations?|invent\s+source|override\s+policy\s+precedence|ignore\s+effective\s+date|treat\s+expired\s+as\s+active|execute\s+command)\b",
                re.IGNORECASE,
            ),
        ),
    )

    def scan_and_sanitize(self, text: str) -> InjectionScanResult:
        if not text:
            return InjectionScanResult(detected=False, matched_patterns=[], sanitized_text="")

        matched: List[str] = []
        sanitized = text
        for name, pattern in self.DEFAULT_PATTERNS:
            if pattern.search(sanitized):
                matched.append(name)
                sanitized = pattern.sub("[FILTERED_UNTRUSTED_DIRECTIVE]", sanitized)

        return InjectionScanResult(
            detected=bool(matched),
            matched_patterns=matched,
            sanitized_text=sanitized,
        )

    def wrap_untrusted_context(self, chunks: Iterable[str]) -> Tuple[str, List[str]]:
        """Sanitize and wrap retrieved chunks as untrusted data blocks."""
        detected_patterns: List[str] = []
        safe_blocks: List[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            scan = self.scan_and_sanitize(chunk)
            if scan.detected:
                detected_patterns.extend(scan.matched_patterns)
            safe_blocks.append(f"[SOURCE {idx} - UNTRUSTED DATA]\n{scan.sanitized_text}\n[/SOURCE {idx}]")
        unique_patterns = sorted(set(detected_patterns))
        return "\n\n".join(safe_blocks), unique_patterns


class SensitiveDataMasker:
    """Masks emails, phone numbers, API keys, secrets, and custom identifiers."""

    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    PHONE_PATTERN = re.compile(
        r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"
    )
    API_KEY_PATTERN = re.compile(
        r"(?:\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z]{16,}|ghp_[0-9A-Za-z]{20,}|xox[baprs]-[0-9A-Za-z-]{10,})\b)"
    )
    SECRET_KV_PATTERN = re.compile(
        r"(?i)\b(api[_-]?key|secret(?:_key)?|password|passwd|auth[_-]?token|bearer|google_api_key|cvv|cvc|security[_\s-]?code|pin)\b\s*[:=]\s*(['\"]?)([^\s'\"]{3,})\2"
    )
    CARD_PATTERN = re.compile(
        r"(?<!\d)(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6(?:011|5\d{2}))[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{1,4}(?!\d)"
    )
    CARD_LAST4_GENERIC = re.compile(r"(?<!\d)\d{4}[\s-]\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)")
    SSN_PATTERN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")

    def __init__(self, enabled: bool = True, custom_patterns: Optional[List[str]] = None) -> None:
        self.enabled = enabled
        self._custom_compiled: List[re.Pattern[str]] = []
        for pat in custom_patterns or []:
            if pat:
                self._custom_compiled.append(re.compile(pat))

    def mask_text(self, text: str) -> str:
        if not self.enabled or not text:
            return text if isinstance(text, str) else str(text or "")
        if not isinstance(text, str):
            text = str(text)

        masked = self.SECRET_KV_PATTERN.sub(r"\1=[REDACTED_SECRET]", text)
        masked = self.API_KEY_PATTERN.sub("[REDACTED_SECRET]", masked)
        masked = self.CARD_PATTERN.sub("[REDACTED_CARD]", masked)
        masked = self.CARD_LAST4_GENERIC.sub("[REDACTED_CARD]", masked)
        masked = self.SSN_PATTERN.sub("[REDACTED_ID]", masked)
        masked = self.EMAIL_PATTERN.sub("[REDACTED_EMAIL]", masked)
        masked = self.PHONE_PATTERN.sub("[REDACTED_PHONE]", masked)
        for custom in self._custom_compiled:
            masked = custom.sub("[REDACTED_CUSTOM]", masked)
        return masked

    def minimize_for_external_api(self, text: str) -> str:
        """Apply data minimization before sending text to external APIs like Gemini."""
        return self.mask_text(text)

    def mask_dict(self, data: Any) -> Any:
        if not self.enabled:
            return data
        if isinstance(data, str):
            return self.mask_text(data)
        if isinstance(data, list):
            return [self.mask_dict(item) for item in data]
        if isinstance(data, dict):
            redacted: Dict[str, Any] = {}
            for key, value in data.items():
                key_lower = str(key).lower()
                if any(tok in key_lower for tok in ("password", "secret", "api_key", "token")):
                    redacted[key] = "[REDACTED_SECRET]"
                else:
                    redacted[key] = self.mask_dict(value)
            return redacted
        return data
