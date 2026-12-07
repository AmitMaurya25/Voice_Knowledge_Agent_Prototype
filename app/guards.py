"""Deterministic server-side guards. Nothing in this module calls a model.

Word lists are START VALUES (spec 9.3). They must be tested with real speakers
in Hindi, Tamil and Hinglish/Tanglish before the demo is treated as final.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import unicodedata
from dataclasses import dataclass

ALLOWED_ACTIONS = frozenset({"log_fault", "create_ticket"})
URGENCIES = frozenset({"normal", "urgent"})
LANGUAGES = frozenset({"en", "hi", "ta", "hinglish", "tanglish"})

_SPLIT_RE = re.compile(r"[\s.,!?;:\"'()\[\]{}।॥/\\|]+")
MACHINE_RE = re.compile(r"^[A-Z]{1,3}-\d{1,4}$")
MACHINE_IN_TEXT_RE = re.compile(r"\b[A-Z]{1,3}-\d{1,4}\b")
CITATION_RE = re.compile(r"\b(?:SOP|MAN|TKT|WIKI|CHAT|FLT|HND)-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")

# Negation / hesitation: any hit refuses execution. Checked first (spec 9.3 layer 1).
NEGATION_TOKENS = frozenset({
    "nahi", "nahin", "nahee", "no", "nope", "cancel", "mat", "ruko", "ruk", "wait",
    "stop", "par", "lekin", "but", "galat", "wrong", "illa", "illai", "venda", "vendam",
    "venam", "नहीं", "नही", "मत", "रुको", "रुक", "लेकिन", "पर", "இல்லை", "வேண்டாம்", "வேணாம்",
})
NEGATION_PHRASES = (("ek", "minute"), ("ek", "second"), ("ek", "pal"), ("not", "now"))

# Explicit refusal: refuses AND cancels the pending draft (spec 18: "User says no/cancel").
CANCEL_TOKENS = frozenset({
    "nahi", "nahin", "nahee", "no", "cancel", "mat", "galat", "illa", "illai",
    "venda", "vendam", "venam", "नहीं", "नही", "मत", "இல்லை", "வேண்டாம்", "வேணாம்",
})

AFFIRMATIVE_TOKENS = frozenset({
    "haan", "ha", "ji", "ok", "okay", "yes", "sari", "seri", "aam", "sure",
    "हाँ", "हां", "जी", "ठीक", "सही", "ஆமா", "ஆம்", "சரி", "ஓகே",
})
AFFIRMATIVE_PHRASES = (("theek", "hai"), ("kar", "do"), ("log", "karo"), ("ठीक", "है"), ("कर", "दो"))


class ValidationError(ValueError):
    """Raised for malformed tool arguments. Message is safe to return to the model."""


@dataclass(frozen=True)
class ConfirmationResult:
    ok: bool
    reason: str
    cancel_requested: bool = False


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Keeps Devanagari and Tamil combining marks intact."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    return [t.strip("-") for t in _SPLIT_RE.split(text) if t.strip("-")]


def _has_phrase(tokens: list[str], phrases: tuple[tuple[str, ...], ...]) -> bool:
    for phrase in phrases:
        n = len(phrase)
        if any(tuple(tokens[i:i + n]) == phrase for i in range(len(tokens) - n + 1)):
            return True
    return False


def check_confirmation(
    transcript: str,
    confidence: float | None,
    *,
    max_words: int = 6,
    min_confidence: float = 0.6,
) -> ConfirmationResult:
    """Three layers, in spec order, on the user's own transcript.

    Confidence is None when the speech provider does not report it. In that case
    layer 3 is inactive and the server records the gap; layers 1 and 2 still apply.
    """
    tokens = tokenize(transcript)
    if not tokens:
        return ConfirmationResult(False, "empty_transcript")

    # Layer 1: negation first.
    if any(t in NEGATION_TOKENS for t in tokens) or _has_phrase(tokens, NEGATION_PHRASES):
        cancel = any(t in CANCEL_TOKENS for t in tokens)
        return ConfirmationResult(False, "negation", cancel_requested=cancel)

    # Layer 2: short reply that contains an affirmative.
    if len(tokens) > max_words:
        return ConfirmationResult(False, "too_long")
    if not (any(t in AFFIRMATIVE_TOKENS for t in tokens) or _has_phrase(tokens, AFFIRMATIVE_PHRASES)):
        return ConfirmationResult(False, "no_affirmative")

    # Layer 3: confidence, when the provider supplies it.
    if confidence is not None and confidence < min_confidence:
        return ConfirmationResult(False, "low_confidence")

    return ConfirmationResult(True, "ok")


def normalize_machine_id(raw: object) -> str:
    if not isinstance(raw, str):
        raise ValidationError("machine_id must be a string such as M-14")
    match = re.fullmatch(r"\s*([A-Za-z]{1,3})\s*[- ]?\s*(\d{1,4})\s*", raw)
    if not match:
        raise ValidationError("machine_id must look like M-14")
    return f"{match.group(1).upper()}-{match.group(2).lstrip('0') or '0'}"


def clean_text(raw: object, max_len: int, field: str, min_len: int = 1) -> str:
    if not isinstance(raw, str):
        raise ValidationError(f"{field} must be text")
    cleaned = "".join(ch for ch in raw if ch.isprintable() or ch in " \t")
    cleaned = " ".join(cleaned.split())
    if len(cleaned) < min_len:
        raise ValidationError(f"{field} is too short")
    if len(cleaned) > max_len:
        raise ValidationError(f"{field} is longer than {max_len} characters")
    return cleaned


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def tokens_match(token: str, stored_hash: str) -> bool:
    return hmac.compare_digest(token_hash(token), stored_hash)


def extract_citations(text: str) -> set[str]:
    return set(CITATION_RE.findall(text or ""))


def extract_machine_mentions(text: str) -> set[str]:
    return set(MACHINE_IN_TEXT_RE.findall(text or ""))


def check_citations(text: str, allowed_ids: set[str], allowed_machines: set[str]) -> list[str]:
    """Deterministic citation check (spec 9.1.3). Returns the IDs that were not grounded.

    This guarantees traceability of cited IDs. It does not verify every spoken word.
    """
    missing = sorted(extract_citations(text) - allowed_ids)
    missing += sorted(f"machine:{m}" for m in extract_machine_mentions(text) - allowed_machines)
    return missing
