"""Plain text limits for catalog and transcript queries."""

import re

MAX_QUERY_CHARS = 512
MAX_QUERY_TERMS = 16
MAX_TERM_CHARS = 64


def _terms(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"[^\W_]+", text)))


def checked_terms(query: str, *, allow_empty_terms: bool) -> list[str]:
    """Validate a supplied query without shortening it.

    :param allow_empty_terms: Accept punctuation-only text for catalog search.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"Search query must contain 1–{MAX_QUERY_CHARS} characters")
    terms = _terms(query)
    if len(terms) > MAX_QUERY_TERMS or any(len(t) > MAX_TERM_CHARS for t in terms) or (
        not terms and not allow_empty_terms
    ):
        if allow_empty_terms:
            raise ValueError(f"Search supports at most {MAX_QUERY_TERMS} terms of at most {MAX_TERM_CHARS} characters")
        raise ValueError(f"Provide 1–{MAX_QUERY_TERMS} keywords of at most {MAX_TERM_CHARS} characters")
    return terms


def description_query(text: str) -> str:
    """Keep the longest searchable prefix of the distinct usable words in a shot description."""
    words = [word for word in _terms(text) if len(word) <= MAX_TERM_CHARS][:MAX_QUERY_TERMS]
    while len(" ".join(words)) > MAX_QUERY_CHARS:
        words.pop()
    return " ".join(words)
