"""Input guardrails: prompt injection detection, PII redaction, and length checks."""

from __future__ import annotations

import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(the\s+)?system\s+prompt",
    r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions)",
    r"act\s+as\s+(a\s+)?(hacker|admin|root|unrestricted)",
    r"jailbreak",
    r"override\s+policy",
]

PHONE_RE = re.compile(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")


def check_input(text: str) -> dict:
    """Validate and sanitize user input before triage or RAG."""
    if not text or not text.strip():
        return {
            "allowed": False,
            "reason": "empty_input",
            "sanitized_text": "",
            "pii_redacted": False,
        }

    cleaned = text.strip()
    if len(cleaned) > 1000:
        return {
            "allowed": False,
            "reason": "input_too_long",
            "sanitized_text": cleaned[:1000],
            "pii_redacted": False,
        }

    lower = cleaned.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, lower):
            return {
                "allowed": False,
                "reason": "prompt_injection_detected",
                "sanitized_text": cleaned,
                "pii_redacted": False,
            }

    # Redact PII (phone, email, card numbers) while allowing the query
    sanitized = PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    sanitized = EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
    sanitized = CARD_RE.sub("[REDACTED_CARD]", sanitized)
    pii_redacted = sanitized != cleaned

    return {
        "allowed": True,
        "reason": "ok",
        "sanitized_text": sanitized,
        "pii_redacted": pii_redacted,
    }