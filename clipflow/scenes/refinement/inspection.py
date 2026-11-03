"""Worker bounding policy and safe source-span inspection for selected scenes."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Optional

from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.refinement.shot_bounds import trimmed_source_spans


def validate_scene_workers(requested: Optional[int]) -> None:
    """Reject worker limits other than a positive integer or automatic selection.

    :param requested: Worker count or None for automatic sizing.
    :raises ValueError: If requested is not a positive integer or None.
    """
    if requested is not None and (
        isinstance(requested, bool) or not isinstance(requested, int) or requested < 1
    ):
        raise ValueError("scene_workers must be a positive integer or None (auto)")


def resolve_scene_workers(scene_count: int, requested: Optional[int] = None) -> int:
    """Bound explicit limits by work size; auto uses half the CPUs, capped at four.

    :param scene_count: Total scenes to inspect.
    :param requested: Requested worker count or None for automatic.
    :returns: Effective worker count.
    """
    validate_scene_workers(requested)
    if requested is None:
        cpu_count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        # Each native decoder can use several threads of its own.
        requested = min(4, max(1, cpu_count // 2))
    return max(1, min(scene_count, requested))


def inspect_visual_sources(
    selected_ids: Sequence[int],
    candidates: Sequence[CandidateSegment],
    *,
    scene_workers: Optional[int] = None,
) -> dict[str, list[tuple[float, float]]]:
    """Inspect selected candidate extents and return their measured safe source spans.

    :param selected_ids: Candidate indices to inspect.
    :param candidates: Full sequence of candidate segments.
    :param scene_workers: Worker pool size or None for auto.
    :returns: Original-video seconds keyed by candidate index; empty means unusable.
    :raises ValueError: If candidate indices are invalid or inspection fails.
    """
    evidence, _ = _inspect_visual_sources(selected_ids, candidates, scene_workers, collect_errors=False)
    return evidence


def inspect_visual_sources_batch(
    selected_ids: Sequence[int],
    candidates: Sequence[CandidateSegment],
    *,
    scene_workers: Optional[int] = None,
) -> tuple[dict[str, list[tuple[float, float]]], dict[int, Exception]]:
    """Inspect scenes together, returning ordered evidence and per-scene failures.

    Decoders stay worker-local and are released before results are returned.
    Pool/infrastructure failures still raise; ordinary scene failures are isolated.
    """
    return _inspect_visual_sources(selected_ids, candidates, scene_workers, collect_errors=True)


def _inspect_visual_sources(selected_ids, candidates, scene_workers, *, collect_errors):
    """Share decoding while retaining strict callers' original failure precedence."""
    if any(type(index) is not int or not 0 <= index < len(candidates) for index in selected_ids):
        raise ValueError("Selected candidate IDs must be valid integer indices")
    selected = list(dict.fromkeys(selected_ids))
    from clipflow.scenes.refinement.engine import prepare_selected_shots

    prepared = prepare_selected_shots(candidates, selected, scene_workers=scene_workers)
    try:
        if prepared._preparation_error is not None:
            raise prepared._preparation_error
        evidence, errors = {}, {}
        for index in selected:
            try:
                spans = prepared._inspection.stable_spans(index)
                safe_start, safe_end = prepared._inspection.edges[index]
                evidence[str(index)] = [
                    (start, end)
                    for start, end in trimmed_source_spans(spans, safe_start, safe_end)
                    if end > start
                ]
            except Exception as error:
                if not collect_errors:
                    raise
                errors[index] = error
        return evidence, errors
    finally:
        prepared.close()
