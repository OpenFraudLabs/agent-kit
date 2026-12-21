"""Remove secrets from anything before it is logged or sent out.

The audit trail must be safe to hand to an auditor, so card numbers, BVN, NIN,
one-time codes and passwords never reach it in full.
"""

from __future__ import annotations

import re
from typing import Any

MASK = "[REDACTED]"

_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_ID_WITH_WORD = re.compile(r"\b(bvn|nin|ssn)\b([^\d\n]{0,15})(\d[\d -]{9,13}\d)", re.I)
_BVN_ALONE = re.compile(r"\b22\d{9}\b")  # BVNs are 11 digits starting with 22
# A code after "OTP", "PIN" or "CVV" must contain a digit, so ordinary words ("enter your PIN below") stay readable.
_CODE_WITH_WORD = re.compile(r"\b(otp|pin|cvv|token)\b((?:[^\w\n]|\s(?:is|was|code)\s){0,12})([A-Za-z]*\d[A-Za-z0-9]{2,31})", re.I)
_PASSWORD_WITH_WORD = re.compile(r"\b(password|passcode)\b(\s*(?:is|=|:)\s*)(\S{3,64})", re.I)
_API_KEY = re.compile(r"\b(sk|rk|pk)[-_](?:live|test|ant|proj)?[-_]?[A-Za-z0-9_-]{16,}\b")


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _mask_card(m: re.Match) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    if len(digits) == 13 and digits.startswith("234"):
        return m.group(0)  # a Nigerian phone number in international form, not a card
    if 13 <= len(digits) <= 19 and _luhn_ok(digits):
        return f"{MASK} card ending {digits[-4:]}"
    return m.group(0)


def redact_text(text: str) -> str:
    text = _API_KEY.sub(MASK, text)
    text = _ID_WITH_WORD.sub(lambda m: f"{m.group(1)}{m.group(2)}{MASK}", text)
    text = _BVN_ALONE.sub(MASK, text)
    text = _CODE_WITH_WORD.sub(lambda m: f"{m.group(1)}{m.group(2)}{MASK}", text)
    text = _PASSWORD_WITH_WORD.sub(lambda m: f"{m.group(1)}{m.group(2)}{MASK}", text)
    text = _CARD.sub(_mask_card, text)
    return text


def redact(value: Any) -> Any:
    """Redact strings inside any JSON-like value (dicts, lists, strings)."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value
