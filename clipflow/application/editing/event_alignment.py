"""Place source events on a fixed chapter preview timeline."""

import math

from clipflow.contracts.retiming import preview_frame


def _action_margins(clip, event, start, spans, first, stop, fps, origin, samples):
    """Check the requested source interval and suggest a feasible frame without moving it."""
    span = event["action_span"]
    i, source, target = event["clip"], event["source_event"], event["target_beat"]
    a, b = clip["timeline_start"], clip["timeline_end"]
    speed = clip.get("speed", 1.0)
    if speed <= 0:
        raise ValueError(f"clip {i}: action_span requires forward playback")
    length = clip["source_end"] - clip["source_start"]
    coverage = min(length, (stop - first) * speed / fps) if samples is None else length

    def fits(left):
        return (left <= span[0] + 1e-9 and left + coverage >= span[1] - 1e-9 and
                any(lo <= left and left + length <= hi - 1 / fps + 1e-9 for lo, hi in spans))

    if not fits(start):
        def feasible_times():
            for j in range(stop - first):
                at = origin + (first + j) / fps
                delta = j * speed / fps if samples is None else samples[j] - clip["source_start"]
                if a <= at < b and fits(source - delta):
                    yield at

        closest = min(feasible_times(), key=lambda t: abs(t - target), default=None)
        hint = ("no feasible frame" if closest is None else f"nearest feasible song second {closest:.9f}")
        raise ValueError(f"clip {i}: action_span does not fit the safe trim at this target, {hint}")
    return dict(source_margin_before=max(0.0, span[0] - start),
                source_margin_after=max(0.0, start + coverage - span[1]))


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
        if not isinstance(event, dict) or set(event) - {"action_span"} != {"clip", "source_event", "target_beat"}:
            raise ValueError("each event needs clip, source_event and target_beat")
        i, source, target = event["clip"], event["source_event"], event["target_beat"]
        if type(i) is not int or not 0 <= i < len(clips):
            raise ValueError(f"event clip must be an index from 0 to {len(clips) - 1}")
        if i in reports:
            raise ValueError(f"clip {i}: give only one event")
        if any(type(t) not in (int, float) or t < 0 or not math.isfinite(t) for t in (source, target)):
            raise ValueError(f"clip {i}: event times must be finite nonnegative seconds")
        if "action_span" in event:
            span = event["action_span"]
            if (not isinstance(span, list) or len(span) != 2
                    or any(type(t) not in (int, float) or not math.isfinite(t) for t in span)
                    or not 0 <= span[0] <= source < span[1]):
                raise ValueError(f"clip {i}: action_span needs [start, end) containing source_event in source seconds")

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
        samples = None
        if ramps and i in ramps:
            from clipflow.application.editing.retiming import ramp_map

            curve = ramp_map(clip, ramps[i])
            samples = curve.sample_frames(stop - first)
            offset = samples[frame - first] - clip["source_start"]
        start = source - offset
        end = start + (clip["source_end"] - clip["source_start"])
        spans = timing["safe_spans"][str(i)]
        extra = {}
        if "action_span" in event:
            extra = _action_margins(clip, event, start, spans, first, stop, fps, origin, samples)
        if not (start <= source < end and any(
            lo <= start and end <= hi - 1 / fps + 1e-9 for lo, hi in spans
        )):
            raise ValueError(
                f"clip {i}: event needs source [{start:.6f}, {end:.6f}) plus one frame of margin "
                f"inside {spans}. Widen the trim, shorten the hold or change the target"
            )
        placed[i] = dict(clip, source_start=start, source_end=end)
        planned = origin + frame / fps
        reports[i] = dict(event, **extra, preview_frame=frame, fps=fps, planned_song_time=round(planned, 6),
                          offset_ms=round((planned - target) * 1000, 3))
    return placed, reports
