"""Check concrete visual needs against bounded sampled scene evidence."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from clipflow.contracts.inference import ModelRequest
from clipflow.scenes.models import SearchDecision, SearchVerification
from clipflow.scenes.vlm.prompts import SEARCH_VERIFICATION_PROMPT


def prepare_search_verification(
    queries: Sequence[str],
    scenes: Sequence[dict[str, Any]],
    cards: Sequence[Any],
    pairs: Sequence[tuple[int, int]],
) -> ModelRequest:
    """Prepare one bounded request with exact pairs and chronological source samples.

    :param queries: Nonempty query strings (1 to 8).
    :param scenes: Scene metadata dictionaries with source range and sample times (1 to 30).
    :param cards: Aligned scene cards.
    :param pairs: Unique (query_index, scene_index) tuples (1 to 240).
    :returns: Prepared inference model request.
    :raises ValueError: If counts, ranges, or pair references are invalid.
    """
    if (
        not 1 <= len(queries) <= 8
        or any(not isinstance(q, str) or not q.strip() or len(q) > 512 for q in queries)
        or not 1 <= len(scenes) <= 30
        or len(cards) != len(scenes)
        or not 1 <= len(pairs) <= 240
        or len(set(pairs)) != len(pairs)
    ):
        raise ValueError("Verification needs 1–8 queries, 1–30 scenes and distinct aligned pairs")
    if sorted(c.candidate_index for c in cards) != list(range(len(scenes))):
        raise ValueError("Verification cards must cover each scene exactly once")
    for scene in scenes:
        start, end = scene["source_range"]
        times = scene["sample_times"]
        if (
            any(type(v) not in (int, float) or not math.isfinite(v) for v in (start, end))
            or start < 0
            or end <= start
            or not times
            or any(type(t) not in (int, float) or not math.isfinite(t) or not start <= t < end for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))
        ):
            raise ValueError("Verification samples must be ordered source times within the scene")
    if any(
        not isinstance(c.image_bytes, bytes) or not c.image_bytes or c.mime_type != "image/jpeg"
        for c in cards
    ):
        raise ValueError("Verification requires sampled JPEG evidence")
    if any(
        type(q) is not int or type(s) is not int or not 0 <= q < len(queries) or not 0 <= s < len(scenes)
        for q, s in pairs
    ):
        raise ValueError("Verification pairs must reference supplied queries and scenes")
    return ModelRequest(
        SEARCH_VERIFICATION_PROMPT,
        {
            "queries": list(queries),
            "scenes": [dict(scene_id=i, **s) for i, s in enumerate(scenes)],
            "pairs": [dict(query_index=q, scene_id=s) for q, s in pairs],
        },
        sorted(cards, key=lambda c: c.candidate_index),
        SearchVerification,
    )


def parse_search_verification(
    raw: str,
    expected_pairs: Sequence[tuple[int, int]],
) -> list[SearchDecision]:
    """Reject missing, duplicate or invented pairs before accepting any decisions.

    :param raw: Raw JSON response string from model.
    :param expected_pairs: Expected sequence of (query_index, scene_id) pairs.
    :returns: Decisions matching order of expected pairs.
    :raises ValueError: If decisions do not exactly match expected pairs.
    """
    parsed = SearchVerification.model_validate_json(raw)
    pairs = [(d.query_index, d.scene_id) for d in parsed.decisions]
    if len(pairs) != len(set(pairs)) or set(pairs) != set(expected_pairs):
        raise ValueError("Verification response must cover exactly the supplied query-scene pairs")
    by_pair = dict(zip(pairs, parsed.decisions))
    return [by_pair[pair] for pair in expected_pairs]
