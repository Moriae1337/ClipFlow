"""Choose musical cut density before allocating original dialogue."""

from clipflow.contracts.inference import ModelRequest
from clipflow.music.constants import MIN_CUT_DURATION, MIN_FINAL_DURATION
from clipflow.music.models import CutGrid, PacingSpan
from clipflow.music.pacing import select_cut_points
from clipflow.planning.defaults import CANDIDATE_FIT_TOLERANCE_SECONDS
from clipflow.planning.models import MusicPacingPlan
from clipflow.planning.prompts import PACING_PROMPT


def plan_music_pacing(provider, music, interpretation, brief, *, max_shot_duration, scene_count):
    """Validate one pacing proposal and at most one repair before voice planning.

    :returns: Shared cut grid containing measured beats and exact music-window edges.
    :raises ValueError: If neither proposal covers the window with usable source holds.
    """
    request = ModelRequest(
        PACING_PROMPT,
        {
            "version": "music-pacing-v1",
            "brief": brief,
            "music_window": {"start": music.best_start, "end": music.best_end},
            "music_interpretation": interpretation,
            "bpm": music.bpm,
            "beats": [
                beat.model_dump() for beat in music.beats if music.best_start <= beat.time <= music.best_end
            ],
            "max_shot_duration": max_shot_duration,
            "scene_count": scene_count,
        },
        [],
        MusicPacingPlan,
    )
    hint = None
    for attempt in range(2):
        raw = provider.generate(request, **({"repair_hint": hint} if hint else {}))
        try:
            plan = MusicPacingPlan.model_validate_json(raw)
            start, end = music.best_start, music.best_end
            spans = []
            for part in plan.parts:
                stop = end if abs(part.end - end) <= 1e-6 else part.end
                if not start < stop <= end:
                    raise ValueError("Pacing parts must increase within the music window")
                spans.append(PacingSpan(start, stop, part.energy, part.beat_stride, 0, part.reason))
                start = stop
            if start != end:
                raise ValueError("Pacing parts must cover the full music window")
            points = select_cut_points(music, tuple(spans), MIN_CUT_DURATION, MIN_FINAL_DURATION)
            if (
                max(b.time - a.time for a, b in zip(points, points[1:]))
                > max_shot_duration + CANDIDATE_FIT_TOLERANCE_SECONDS
            ):
                raise ValueError("Pacing hold exceeds the longest available source scene; reduce beat_stride")
            if len(points) - 1 > scene_count:
                raise ValueError(
                    "Pacing needs more unique source scenes than available; increase beat_stride"
                )
            return CutGrid(points, MIN_CUT_DURATION, MIN_FINAL_DURATION, tuple(spans))
        except ValueError as error:
            if attempt:
                raise
            hint = str(error) + "; return a complete revised MusicPacingPlan."
