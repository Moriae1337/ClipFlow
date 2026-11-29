"""Couple full source-voice placement to measured-event visual timing."""

import math
from typing import Any, Mapping, Optional, Sequence

from clipflow.contracts.music import MusicAnalysis
from clipflow.dialogue.constants import MIN_PHRASE_PAUSE_SECONDS
from clipflow.dialogue.story.source_sync import (
    MAX_PICTURE_PREROLL_SECONDS,
    first_phrase_end,
    own_shot,
    sync_span,
    sync_window,
)
from clipflow.dialogue.story.speech_cuts import speech_cut_preferences
from clipflow.dialogue.story.timing import DialoguePlacementPolicy
from clipflow.planning import time_ordered_sequence

TIMING_POLICY = "joint-source-voice-v4-source-sync"


def time_dialogue_sequence(
    music: MusicAnalysis,
    safe_spans: list,
    options: list[dict[str, Any]],
    anchors: list[int],
    *,
    region: tuple[float, float],
    max_nodes: int = 512,
    words_by_cue: Optional[Mapping[str, Sequence[tuple[float, float, str]]]] = None,
    source_shots: Optional[Mapping[str, tuple[float, float]]] = None,
    sync_marks: Optional[Mapping[str, str]] = None,
    **timing_options: Any,
) -> dict:
    """Find a complete bounded voice/visual placement, keeping every cue in source form.

    :param anchors: Per-cue visual part indexes, in playback order; voice may cross cuts.
    :param region: Soft placement preference in original music-file seconds, not a boundary.
    :param words_by_cue: Optional source-time words per cue; cuts then prefer word boundaries.
    :param source_shots: Optional source shot ranges by shot ID; each cue with words then opens on
        its own shot in sync where that fits, and only if no placement fits do all cues stay voice-over.
    :param sync_marks: Optional model-marked first phrase per cue ID; see ``first_phrase_end``.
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
    chapter_indices = timing_options.pop("chapter_indices", None)
    min_hold = timing_options.get("min_hold", 0.8)

    def own_sync_room(option: dict[str, Any]) -> float:
        """Most footage a synced opening of this cue could add: its own shot from just before the voice."""
        words = (words_by_cue or {}).get(option["cue_id"], ())
        if not words or not source_shots or (sync_marks is not None and option["cue_id"] not in sync_marks):
            return 0.0
        end, _ = first_phrase_end(words, (sync_marks or {}).get(option["cue_id"]))
        shots = list(source_shots.values())
        shot = sync_span(option["source_start"], end, shots) or own_shot(
            option["source_start"], option["source_end"], shots
        )
        return 0.0 if shot is None else max(0.0, shot[1] - max(shot[0], option["source_start"] - MAX_PICTURE_PREROLL_SECONDS))

    # Live c64e68e7: the last line sat on part 13 of 15, whose shots hold 3.3 s for a 6.7 s line,
    # so every leaf failed; name the cue at once instead of exhausting the search.
    capacity = [sum(b - a for a, b in spans) for spans in safe_spans]
    for index, part in enumerate(anchors):
        tail = sum(capacity[part:]) + sum(own_sync_room(o) for o in options[index:])
        if tail + 1e-6 < remaining[index]:
            raise ValueError(
                f"Cue {options[index]['cue_id']} opens on part {part}: the shots from there hold "
                f"{tail:.1f} s of footage, but the voice from there runs {remaining[index]:.1f} s. "
                "Anchor it to an earlier part or give the needs after it longer shots; keep the shot count."
            )
    # Live 26092e2e: a 10.4 s line on part 0 and two lines on part 2, whose parts 0-2 hold 10.3 s;
    # every leaf failed and only "budget exhausted" came back, twice. Name the pair at once.
    for later in range(1, len(options)):
        for index in range(later):
            first, last = anchors[index], anchors[later]
            room = sum(capacity[first : last + 1]) + sum(own_sync_room(o) for o in options[index:later])
            voice = remaining[index] - remaining[later]
            if room + 1e-6 < voice:
                raise ValueError(
                    f"Cue {options[later]['cue_id']} opens on part {last}, but the voice before it from cue "
                    f"{options[index]['cue_id']} (part {first}) runs {voice:.1f} s while parts {first}-{last} hold "
                    f"{room:.1f} s of footage. Anchor the later cue to a later part; keep the shot count."
                )
    nodes, exhausted = 0, False
    # Live 1310a169: voices packed at the start while their anchored parts sat at the end, so 512
    # leaves failed; a voice-free visual timing shows where each anchored part lands.
    try:
        visual = time_ordered_sequence(
            music,
            safe_spans,
            duration=music.best_duration,
            fixed_start=music.best_start,
            **({"chapter_indices": chapter_indices} if chapter_indices is not None else {}),
            **timing_options,
        )
        guide: Optional[list[float]] = [visual["placements"][p]["timeline_start"] for p in anchors]
    except ValueError:
        guide = None

    def sync_clips(voices: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Return the source-synced opening of every placed cue whose own shot fits one."""
        syncs: dict[str, dict[str, Any]] = {}
        for voice in voices:
            words = (words_by_cue or {}).get(voice["cue_id"], ())
            if not words:
                continue
            if sync_marks is not None and voice["cue_id"] not in sync_marks:
                continue  # The outline chose voice-over over other shots for this line.
            end, rule = first_phrase_end(words, (sync_marks or {}).get(voice["cue_id"]))
            shots = list((source_shots or {}).values())
            shot = sync_span(voice["source_start"], end, shots) or own_shot(
                voice["source_start"], voice["source_end"], shots
            )
            if shot is None:
                continue
            shift = voice["timeline_start"] - voice["source_start"]
            window = sync_window(shift, voice["timeline_start"], shot, end, events, words)
            if window is None or window[1] - window[0] < min_hold or window[1] > limit:
                continue
            syncs[voice["cue_id"]] = dict(
                cue_id=voice["cue_id"],
                shot_id=next(k for k, v in (source_shots or {}).items() if v[0] == shot[0]),
                source_start=window[0] - shift,
                source_end=window[1] - shift,
                timeline_start=window[0],
                timeline_end=window[1],
                phrase_rule=rule,
            )
        return syncs

    def slot_order(voices: list[dict[str, Any]], syncs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Put each sync clip before its anchor part, or after it when that slot is taken or first."""
        slots: list[dict[str, Any]] = [dict(kind="part", part_index=i) for i in range(len(safe_spans))]
        for part, voice in zip(anchors, voices):
            if voice["cue_id"] not in syncs:
                continue
            position = next(j for j, s in enumerate(slots) if s.get("part_index") == part)
            # A sync never opens the edit, and two syncs never touch: the part between them leads in.
            if position == 0 or slots[position - 1]["kind"] == "sync":
                position += 1
            slots.insert(position, dict(kind="sync", cue_id=voice["cue_id"]))
        return slots

    def search(index: int, earliest: float, voices: list[dict[str, Any]]) -> Any:
        nonlocal nodes, exhausted
        if nodes >= max_nodes:
            exhausted = True
            return None
        nodes += 1
        if index == len(options):
            syncs = sync_clips(voices) if use_sync else {}
            if use_sync and not syncs:
                return None
            slots = slot_order(voices, syncs)
            spans, required, locks, chapters = [], [], [], []
            for j, slot in enumerate(slots):
                if slot["kind"] == "part":
                    part = slot["part_index"]
                    spans.append(safe_spans[part])
                    required.append(
                        [
                            v["timeline_start"]
                            for a, v in zip(anchors, voices)
                            if a == part and v["cue_id"] not in syncs
                        ]
                    )
                    locks.append(None)
                else:
                    sync = syncs[slot["cue_id"]]
                    # One extra frame of capacity: timing keeps a frame of safety inside each span.
                    spans.append([(sync["source_start"], sync["source_end"] + 1 / fps)])
                    required.append([])
                    locks.append((sync["timeline_start"], sync["timeline_end"]))
                    part = slots[j - 1]["part_index"]
                if chapter_indices is not None:
                    chapters.append(chapter_indices[part])
            avoid, preferred = speech_cut_preferences(voices, words_by_cue) if words_by_cue else ((), None)
            try:
                timing = time_ordered_sequence(
                    music,
                    spans,
                    duration=music.best_duration,
                    fixed_start=music.best_start,
                    required_times=required,
                    avoid_spans=avoid,
                    preferred_cuts=preferred,
                    locked_spans=locks if syncs else None,
                    **({"chapter_indices": chapters} if chapter_indices is not None else {}),
                    **timing_options,
                )
            except ValueError:
                return None
            return dict(
                timing,
                voices=voices,
                slots=[dict(s, **syncs[s["cue_id"]]) if s["kind"] == "sync" else s for s in slots],
                voice_search_nodes=nodes,
                voice_policy=TIMING_POLICY,
            )
        latest = limit - remaining[index]
        option = options[index]
        candidates = {earliest, latest, region[0], region[1] - remaining[index], *events}
        if guide is not None:
            candidates.add(guide[index])

        def preference(start: float) -> tuple[float, float]:
            if guide is not None:
                return abs(start - guide[index]), start  # Nearest to its anchored part first.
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

    result = None
    # Synced placements first; a fresh voice-over search keeps today's result when none fits.
    for use_sync in ([True, False] if source_shots and words_by_cue else [False]):
        nodes, exhausted = 0, False
        result = search(0, music.best_start, [])
        if result is not None:
            break
    if result is None:
        raise ValueError(
            "Joint voice search budget exhausted"
            if exhausted
            else "No complete joint voice/visual timing is feasible"
        )
    return result
