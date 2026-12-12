"""Fallback chapters: selected-block footage laid on the beat when planning a chapter failed."""

from typing import Any, Dict, Iterable, Tuple

from clipflow.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.contracts.retiming import available_playback_duration
from clipflow.planning.defaults import DEFAULT_MIN_HOLD_SECONDS

# Hold aimed for between beats; shorter shots take the nearest beat they can fill.
FALLBACK_HOLD_SECONDS = 2.0
# Music without a beat or onset this long ahead is quiet enough to cut off the music.
QUIET_SECONDS = 4.0


def fallback_chapter_plan(
    snapshot: Dict[str, Any],
    selection: Dict[str, Any],
    music,
    start: float,
    end: float,
    video,
    music_path,
    used: Iterable[Tuple[float, float]] = (),
    min_hold: float = DEFAULT_MIN_HOLD_SECONDS,
) -> EditPlan:
    """Lay the selected blocks' shots in source order on the chapter's music, for human review.

    Shots repeat only when the blocks run short of footage.

    :param music: Whole-song analysis (song clock). A cut takes a beat, else an onset, else falls off the
        music at about a two-second hold, as in a beatless outro.
    :param used: ``(source_start, source_end)`` ranges other chapters placed; avoided while other shots remain.
    :raises ValueError: No selected shot can be placed at all.
    """
    blocks = [(b["start"], b["end"]) for b in selection["selected_blocks"]]
    shots = sorted(
        (s["candidate"]["source_start"], s["candidate"]["source_end"])
        for s in snapshot["shots"]
        if s["candidate"]["source_end"] - s["candidate"]["source_start"] >= min_hold
        and any(a <= s["candidate"]["source_start"] < b for a, b in blocks)
    )
    used = list(used)
    fresh = [s for s in shots if not any(a < s[1] and s[0] < b for a, b in used)]
    beats = [start, *sorted(e.time for e in music.beats if start < e.time < end), end]
    onsets = sorted(e.time for e in music.onsets if start < e.time < end)
    clips, t = [], start
    order = fresh + [s for s in shots if s not in fresh]
    # Never cut the song: short blocks repeat their shots; a pass that places none ends the search.
    while order:
        placed = len(clips)
        for a, b in order:
            capacity = available_playback_duration(a, b)
            if capacity < min_hold:
                continue
            hold = min(FALLBACK_HOLD_SECONDS, capacity)
            p = None
            for events in (beats, onsets):
                # A cut closer than one hold to the end would leave a gap no shot can fill.
                fits = [e for e in events if t + min_hold <= e <= t + capacity and (e == end or end - e >= min_hold)]
                if fits:
                    p = end if end in fits else min(fits, key=lambda e: abs(e - t - hold))
                    break
            if p is None:
                # Off the music only where it is quiet ahead: music3's outro has no beats after 182.8 s.
                # Elsewhere a longer shot will reach the next event, so this one is skipped.
                if any(t + min_hold <= e <= t + QUIET_SECONDS and (e == end or end - e >= min_hold)
                       for e in beats[1:] + onsets):
                    continue
                p = end if end - t <= capacity else min(t + hold, end - min_hold)
                if p < t + min_hold:
                    continue
            clips.append(TimelineClip(asset_path=str(video), source_start=a, source_end=a + p - t,
                                      timeline_start=t, timeline_end=p))
            t = p
            if t >= end:
                return EditPlan(music_path=str(music_path), music_start=start, music_end=end, clips=clips)
        if len(clips) == placed:
            break
    raise ValueError(f"Selected blocks cannot fill {start:g}-{end:g} s even as a fallback")


def place_fallback_voice(plan: EditPlan, stems: list, music, min_gap: float = 0.3) -> EditPlan:
    """Spread a chapter's lines over its fallback footage in story order, each starting on a beat.

    A line is never cut: lines that no longer fit before the chapter ends are left out.
    :param stems: ``(asset_path, source_start, source_end)`` per line, in story order.
    :param music: Whole-song analysis (song clock).
    """
    start, end = plan.music_start, plan.music_end
    lengths = [b - a for _, a, b in stems]
    gap = max(0.0, (end - start - sum(lengths)) / (len(stems) + 1))
    beats = sorted(e.time for e in music.beats if start <= e.time < end)
    overlays, t = [], start
    for k, (asset, a, b) in enumerate(stems):
        latest = end - sum(lengths[k:])
        if latest < t:
            break
        aim = min(t + gap, latest)
        on_beat = [e for e in beats if t <= e <= latest]
        at = min(on_beat, key=lambda e: abs(e - aim)) if on_beat else aim
        overlays.append(DialogueOverlay(asset_path=asset, source_start=a, source_end=b,
                                        timeline_start=at, gain=0.75))
        t = at + lengths[k] + min_gap
    return plan.model_copy(update={"dialogue_overlays": overlays})
