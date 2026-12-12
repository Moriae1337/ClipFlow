"""Place source events on a fixed chapter preview timeline."""

import math

from clipflow.contracts.retiming import preview_frame


def align_events(clips: list[dict], events: list[dict], timing: dict, origin: float, ramps=None) -> tuple[list[dict], dict]:
    """Slide source trims to align requested events without moving cuts.

    :param timing: Safe source spans and planning frame rate from the timed assembly.
    :param origin: Song second at preview frame zero.
    :returns: New clips and per-clip estimates on this chapter's preview frame grid.
    :raises ValueError: A request is invalid or cannot fit its clip and safe source span.
    """
    fps = timing["timing"]["fps"]
    placed, reports = list(clips), {}
    for event in events:
        if not isinstance(event, dict) or set(event) != {"clip", "source_event", "target_beat"}:
            raise ValueError("each event needs clip, source_event and target_beat")
        i, source, target = event["clip"], event["source_event"], event["target_beat"]
        if type(i) is not int or not 0 <= i < len(clips):
            raise ValueError(f"event clip must be an index from 0 to {len(clips) - 1}")
        if i in reports:
            raise ValueError(f"clip {i}: give only one event")
        if any(type(t) not in (int, float) or t < 0 or not math.isfinite(t) for t in (source, target)):
            raise ValueError(f"clip {i}: event times must be finite nonnegative seconds")

        clip = clips[i]
        a, b = clip["timeline_start"], clip["timeline_end"]
        if not a <= target < b:
            raise ValueError(f"clip {i}: target_beat must be in song interval [{a:.6f}, {b:.6f})")
        first, stop = preview_frame(a, origin, fps), preview_frame(b, origin, fps)
        frame = preview_frame(target, origin, fps)
        if not first <= frame < stop:
            raise ValueError(f"clip {i}: target rounds outside the clip, choose an earlier beat")
        speed = clip.get("speed", 1.0)
        offset = (frame - first) * speed / fps
        if ramps and i in ramps:
            from clipflow.application.editing.retiming import ramp_map

            curve = ramp_map(clip, ramps[i])
            offset = curve.sample_frames(stop - first)[frame - first] - clip["source_start"]
        start = source - offset
        end = start + (clip["source_end"] - clip["source_start"])
        spans = timing["safe_spans"][str(i)]
        if not (start <= source < end and any(
            lo <= start and end <= hi - 1 / fps + 1e-9 for lo, hi in spans
        )):
            raise ValueError(
                f"clip {i}: event needs source [{start:.6f}, {end:.6f}) plus one frame of margin "
                f"inside {spans}. Widen the trim, shorten the hold or change the target"
            )
        placed[i] = dict(clip, source_start=start, source_end=end)
        planned = origin + frame / fps
        reports[i] = dict(event, preview_frame=frame, fps=fps, planned_song_time=round(planned, 6),
                          offset_ms=round((planned - target) * 1000, 3))
    return placed, reports
