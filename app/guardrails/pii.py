from __future__ import annotations

import re
from pydantic import BaseModel, Field

# Standard Verhoeff dihedral group D5 tables used by UIDAI for Aadhaar validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_AADHAAR_RE = re.compile(r"(?<!\d)(?:\d{4}[\s\-]?\d{4}[\s\-]?\d{4})(?!\d)")
_MOBILE_RE = re.compile(r"(?<!\d)(?:\+91[\-\s]?)?[6-9]\d{9}(?!\d)")


class PIISanitizationResult(BaseModel):
    """Audit-safe PII redaction output (never stores raw PII values)."""

    sanitized_text: str
    had_pii: bool = False
    redacted_types: list[str] = Field(default_factory=list)
    count: int = 0


def verify_verhoeff(number: str) -> bool:
    """Return True if a 12-digit string passes the UIDAI Verhoeff checksum."""
    digits = re.sub(r"[\s\-]", "", number)
    if len(digits) != 12 or not digits.isdigit():
        return False
    if digits[0] in ("0", "1"):
        return False

    checksum = 0
    for idx, ch in enumerate(reversed(digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


def sanitize_user_input(text: str) -> PIISanitizationResult:
    """Redact Indian BFSI PII before any text reaches the LLM or logs.

    Order matters:
    1. Aadhaar (12 digits + Verhoeff) runs before Mobile (10 digits) to avoid partial matches.
    2. PAN & IFSC use word boundaries so scheme/numeric tokens are untouched.
    """
    redacted_types: list[str] = []
    total_count = 0
    current = text

    def _replace_aadhaar(match: re.Match[str]) -> str:
        nonlocal total_count
        candidate = match.group(0)
        if verify_verhoeff(candidate):
            total_count += 1
            if "AADHAAR" not in redacted_types:
                redacted_types.append("AADHAAR")
            return "[REDACTED_AADHAAR]"
        return candidate

    current = _AADHAAR_RE.sub(_replace_aadhaar, current)

    patterns: list[tuple[str, re.Pattern[str], str]] = [
        ("PAN", _PAN_RE, "[REDACTED_PAN]"),
        ("IFSC", _IFSC_RE, "[REDACTED_IFSC]"),
        ("PHONE", _MOBILE_RE, "[REDACTED_PHONE]"),
    ]

    for pii_type, pattern, placeholder in patterns:
        current, hits = pattern.subn(placeholder, current)
        if hits > 0:
            total_count += hits
            redacted_types.append(pii_type)

    return PIISanitizationResult(
        sanitized_text=current,
        had_pii=total_count > 0,
        redacted_types=redacted_types,
        count=total_count,
    )
