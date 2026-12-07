"""Fixed synonym table (spec 10: query expansion is a table, never an LLM).

Each concept groups surface forms across English, Hinglish, Tanglish, Hindi and Tamil.
Extend the table from the labeled evaluation misses; keep it small and reviewed.
"""

from __future__ import annotations

CONCEPTS: dict[str, frozenset[str]] = {
    "belt": frozenset({"belt", "பெல்ட்"}),
    "lockout": frozenset({"lockout", "loto", "லாக்அவுட்"}),
    "open": frozenset({"open", "opening", "திறக்கும்"}),
    "noise": frozenset({
        "noise", "sound", "awaaz", "awaz", "awaazein", "shor", "saththam", "sathdam",
        "आवाज़", "आवाज", "शोर", "சத்தம்",
    }),
    "fault": frozenset({
        "fault", "failure", "kharab", "kharabi", "kharaab", "problem", "breakdown", "galti",
        "pazhudhu", "பழுது", "खराब", "खराबी",
    }),
    "procedure": frozenset({
        "sop", "procedure", "steps", "tarika", "vidhi", "process",
    }),
    "restart": frozenset({
        "restart", "reboot", "shuru",
    }),
    "machine": frozenset({
        "machine", "mashin", "मशीन", "இயந்திரம்", "yantra",
    }),
    "gearbox": frozenset({
        "gearbox", "gear", "gearbox", "गियरबॉक्स",
    }),
}

_TOKEN_TO_CONCEPT: dict[str, str] = {
    token: concept for concept, tokens in CONCEPTS.items() for token in tokens
}

STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "of", "in", "to", "and", "hai", "ka", "ke", "ki", "se",
    "me", "mein", "ho", "raha", "rahi", "ne", "ko", "aa", "kya", "bolta", "bolti", "kar",
    "do", "log", "karo", "la", "enna", "solludhu", "varudhu", "fault", "machine", "mashin",
    "karna", "ko", "kar", "bata", "batao", "aur", "bhi", "ya", "ho", "hain",
})


def canonical(token: str) -> str:
    return _TOKEN_TO_CONCEPT.get(token, token)


def expansions(token: str) -> set[str]:
    """Other surface forms that share a concept with `token`."""
    concept = _TOKEN_TO_CONCEPT.get(token)
    if concept is None:
        return set()
    return set(CONCEPTS[concept]) - {token}
