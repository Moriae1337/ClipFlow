"""Fallback chapters: selected-block footage laid on the beat when planning a chapter failed."""

from typing import Any, Dict, Iterable, Tuple

from clipflow.contracts.plan import EditPlan, TimelineClip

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
    min_hold: float = 0.8,
) -> EditPlan:
    """Lay distinct shots of the selected blocks in source order on the chapter's music, for human review.

    :param music: Whole-song analysis (song clock). A cut takes a beat, else an onset, else falls off the
        music at about a two-second hold, as in a beatless outro.
    :param used: ``(source_start, source_end)`` ranges other chapters placed; avoided while other shots remain.
    :raises ValueError: The selected blocks cannot fill the chapter.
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
    for a, b in fresh + [s for s in shots if s not in fresh]:
        capacity = b - a - 1 / 30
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
    raise ValueError(f"Selected blocks cannot fill {start:g}-{end:g} s even as a fallback")
