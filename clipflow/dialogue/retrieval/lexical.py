"""Prepare bounded keyword searches over selected transcript revisions."""

from itertools import zip_longest
from typing import Sequence

from clipflow.contracts.search import checked_terms
from clipflow.dialogue.store import find_segment_rows


def search_segments(
    connection,
    transcript_ids: Sequence[str],
    query: str,
    *,
    limit: int = 12,
) -> list[dict]:
    """Find original segments matching any keyword in the selected revisions."""
    ids = normalize_transcript_ids(transcript_ids)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("Search limit must be 1–50")
    match = compile_keyword_query(query)
    return find_segment_rows(connection, ids, match, limit=limit)


def merge_search_hits(batches: Sequence[Sequence[dict]]) -> list[dict]:
    """Interleave ranked batches, keeping the first hit per revision and segment."""
    hits: list[dict] = []
    seen: set[tuple[str, int]] = set()

    for row in zip_longest(*batches):
        for hit in row:
            if hit is None:
                continue
            key = (hit["transcript_id"], hit["segment_index"])
            if key in seen:
                continue
            seen.add(key)
            hits.append(hit)

    return hits


def normalize_transcript_ids(transcript_ids: Sequence[str]) -> tuple[str, ...]:
    """Require a nonempty explicit revision scope and remove duplicate IDs."""
    if isinstance(transcript_ids, (str, bytes)) or not isinstance(transcript_ids, Sequence):
        raise ValueError("Provide a sequence of transcript IDs")
    if not transcript_ids or any(not isinstance(key, str) or not key.strip() for key in transcript_ids):
        raise ValueError("Provide nonempty transcript IDs")
    return tuple(dict.fromkeys(transcript_ids))


def compile_keyword_query(query: str) -> str:
    """Compile bounded plain words to a literal OR expression."""
    terms = checked_terms(query, allow_empty_terms=False)
    match = " OR ".join(f'"{term}"' for term in terms)
    return match
