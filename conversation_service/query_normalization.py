from __future__ import annotations

import re


_GENERIC_PREFIX = re.compile(
    r"^(?:(?:can|could|would) you\s+)?(?:please\s+)?"
    r"(?:tell me about|what is|what are|explain|describe|"
    r"give me (?:an overview of|information about))\s+",
    re.IGNORECASE,
)
_DOMAIN_REFERENCE = re.compile(
    r"(?<!\w)(?:als|amyotrophic lateral sclerosis|motor neuron disease|mnd)(?!\w)",
    re.IGNORECASE,
)


def add_implicit_domain(query: str) -> str:
    """Anchor an accepted domain-scoped query when the user omitted ALS/MND."""
    if _DOMAIN_REFERENCE.search(query):
        return query
    return f"{query.strip()} ALS"


def normalize_query(query: str) -> str:
    """Remove generic question framing while retaining the requested topic."""
    normalized = query.strip()
    while True:
        reduced = _GENERIC_PREFIX.sub("", normalized, count=1)
        if reduced == normalized:
            break
        normalized = reduced.strip()

    normalized = re.sub(r"[/_]+", " ", normalized)
    normalized = re.sub(r"\b(?:the|various)\b", " ", normalized, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", normalized).strip(" \t\r\n?.!,").lower()