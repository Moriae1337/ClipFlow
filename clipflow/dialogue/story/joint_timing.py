"""Couple full source-voice placement to measured-event visual timing."""

import math
from typing import Any, Mapping, Optional, Sequence

from clipflow.contracts.music import MusicAnalysis
from clipflow.dialogue.constants import MIN_PHRASE_PAUSE_SECONDS
from clipflow.dialogue.story.speech_cuts import speech_cut_preferences
from clipflow.dialogue.story.timing import DialoguePlacementPolicy
from clipflow.planning import time_ordered_sequence

TIMING_POLICY = "joint-source-voice-v3-speech-cuts"


def time_dialogue_sequence(
    music: MusicAnalysis,
    safe_spans: list,
    options: list[dict[str, Any]],
    anchors: list[int],
    *,
    region: tuple[float, float],
    max_nodes: int = 512,
    words_by_cue: Optional[Mapping[str, Sequence[tuple[float, float, str]]]] = None,
    **timing_options: Any,
) -> dict:
    """Find a complete bounded voice/visual placement, keeping every cue in source form.

    :param anchors: Per-cue visual part indexes, in playback order; voice may cross cuts.
    :param region: Soft placement preference in original music-file seconds, not a boundary.
    :param words_by_cue: Optional source-time words per cue; cuts then prefer word boundaries.
    :raises ValueError: Invalid obligations, infeasibility or explicit search-budget exhaustion.
    """
    if (
        not options
        or len(options) != len(anchors)
        or type(max_nodes) is not int
        or max_nodes < 1
        or any(type(i) is not int or not 0 <= i < len(safe_spans) for i in anchors)
        or anchors != sorted(anchors)
        or len({o["cue_id"] for o in options}) != len(options)
        or not all(math.isfinite(v) for v in region)
        or not music.best_start <= region[0] < region[1] <= music.best_end
    ):
        raise ValueError("Invalid ordered voice anchors or preferred music region")
    policy = DialoguePlacementPolicy()
    used: list[dict[str, Any]] = []
    for option in options:
        if (
            any(not math.isfinite(option[k]) for k in ("source_start", "source_end", "duration"))
            or not 0 <= option["source_start"] < option["source_end"]
            or abs(option["duration"] - (option["source_end"] - option["source_start"])) > 0.001
        ):
            raise ValueError("Invalid full original voice source interval")
        _, issue = policy.check(option, region[0], float("inf"), [], used)
        if issue:
            raise ValueError(issue)
        used.append(option)
    events = sorted(
        {
            point.time
            for point in [*music.beats, *music.onsets]
            if music.best_start <= point.time < music.best_end
        }
    )
    remaining = [
        sum(o["duration"] for o in options[i:]) + MIN_PHRASE_PAUSE_SECONDS * (len(options) - i - 1)
        for i in range(len(options))
    ]
    fps = timing_options.get("fps", 30)
    if type(fps) is not int or fps <= 0:
        raise ValueError("Frame rate must be a positive integer")
    limit = min(music.best_end, music.best_start + round(music.best_duration * fps) / fps)
    nodes, exhausted = 0, False

    def search(index: int, earliest: float, voices: list[dict[str, Any]]) -> Any:
        nonlocal nodes, exhausted
        if nodes >= max_nodes:
            exhausted = True
            return None
        nodes += 1
        if index == len(options):
            required: list[list[float]] = [[] for _ in safe_spans]
            for part, voice in zip(anchors, voices):
                required[part].append(voice["timeline_start"])
            avoid, preferred = speech_cut_preferences(voices, words_by_cue) if words_by_cue else ((), None)
            try:
                timing = time_ordered_sequence(
                    music,
                    safe_spans,
                    duration=music.best_duration,
                    fixed_start=music.best_start,
                    required_times=required,
                    avoid_spans=avoid,
                    preferred_cuts=preferred,
                    **timing_options,
                )
            except ValueError:
                return None
            return dict(timing, voices=voices, voice_search_nodes=nodes, voice_policy=TIMING_POLICY)
        latest = limit - remaining[index]
        option = options[index]
        candidates = {earliest, latest, region[0], region[1] - remaining[index], *events}

        def preference(start: float) -> tuple[float, float]:
            end = start + option["duration"]
            outside = max(0.0, region[0] - start) + max(0.0, end - region[1])
            return outside, start

        choices = sorted(
            (start for start in candidates if earliest <= start <= latest),
            key=preference,
        )
        for start in choices:
            if start < earliest or start > latest + 1e-8:
                continue
            end, issue = policy.check(
                option,
                start,
                limit,
                [(v["timeline_start"], v["timeline_end"]) for v in voices],
                options[:index],
            )
            if issue:
                continue
            placed = dict(
                cue_id=option["cue_id"],
                source_start=option["source_start"],
                source_end=option["source_end"],
                timeline_start=start,
                timeline_end=end,
            )
            result = search(index + 1, end + MIN_PHRASE_PAUSE_SECONDS, [*voices, placed])
            if result is not None:
                return result
            if exhausted:
                return None
        return None

    result = search(0, music.best_start, [])
    if result is None:
        raise ValueError(
            "Joint voice search budget exhausted"
            if exhausted
            else "No complete joint voice/visual timing is feasible"
        )
    return result
