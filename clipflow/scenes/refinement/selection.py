"""Choose source windows and rank nearby replacements without decoding video."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Optional

from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.models import WindowMotionProfile
from clipflow.scenes.refinement.motion_window import TemporalWindowSelector
from clipflow.scenes.refinement.shot_bounds import trimmed_source_spans
from clipflow.scenes.settings import NEARBY_SCENE_SECONDS, SOURCE_SHIFT_TOLERANCE

logger = logging.getLogger(__name__)


def select_source_range(
    candidate: CandidateSegment,
    spans: list[tuple[float, float]],
    edges: tuple[float, float],
    profile: WindowMotionProfile,
    selector: TemporalWindowSelector,
    *,
    duration: float,
    preferred_start: float,
    preserve_end: bool,
    index: int,
) -> Optional[tuple[float, float]]:
    """Select from measured source-clock evidence, retaining the existing edge fallback."""
    safe_start, safe_end = edges
    trimmed = trimmed_source_spans(spans, safe_start, safe_end)
    if any(end - start >= duration for start, end in trimmed):
        spans = trimmed
    elif edges != (candidate.source_start, candidate.source_end):
        logger.warning(
            "Scene %d edge cleanup leaves too little room for %.3fs; keeping original spans",
            index,
            duration,
        )
    return selector.select(profile, spans, duration, preferred_start, preserve_end)


def nearby_candidate_ids(
    candidates: Sequence[CandidateSegment], selected_id: int, duration: float, used: set[int]
) -> list[int]:
    """Rank unused compatible neighbors by source distance, preserving input ties."""
    selected = candidates[selected_id]
    alternatives = sorted(
        (
            index
            for index, candidate in enumerate(candidates)
            if index not in used
            and candidate.file_path == selected.file_path
            and candidate.duration + SOURCE_SHIFT_TOLERANCE >= duration
            and abs(candidate.source_start - selected.source_start) <= NEARBY_SCENE_SECONDS
        ),
        key=lambda index: abs(candidates[index].source_start - selected.source_start),
    )
    return alternatives
