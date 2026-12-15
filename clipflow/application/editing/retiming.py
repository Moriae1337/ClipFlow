"""Playback speed policies for agent-directed editing."""

import math
from typing import List, Optional, Sequence, Tuple


def resolve_speeds(
    speeds: Optional[Sequence[Optional[float]]],
    shot_count: int,
) -> List[float]:
    """Resolve optional playback speeds in shot order.

    :param speeds: Per-shot multipliers; omitted values use normal speed.
    :raises ValueError: If the count or a speed is invalid.
    """
    if speeds is None:
        return [1.0] * shot_count

    if len(speeds) != shot_count:
        raise ValueError(
            f"give speeds: one multiplier or null per shot; "
            f"got {len(speeds)} for {shot_count} shots"
        )

    resolved = []

    for i, speed in enumerate(speeds):
        if speed is None:
            resolved.append(1.0)
            continue

        if (
            type(speed) not in (int, float)
            or not math.isfinite(speed)
            or speed <= 0
        ):
            raise ValueError(
                f"speed of shot {i} must be finite and positive"
            )

        resolved.append(float(speed))

    return resolved


def protect_dialogue_speeds(
    speeds: Sequence[float],
    source_ranges: Sequence[Tuple[float, float]],
    lines: Sequence[dict],
) -> Tuple[List[float], List[int]]:
    """Restore normal playback for shots containing their assigned dialogue.

    :param source_ranges: Kept source intervals in shot order, in seconds.
    :param lines: Resolved source dialogue spans with assigned clip indices.
    :returns: Effective speeds and the indices changed to normal playback.
    :raises ValueError: If shot counts differ or a line targets an unknown clip.
    """
    if len(speeds) != len(source_ranges):
        raise ValueError("Expected one speed per source range")

    resolved = list(speeds)
    locked = []

    for line in lines:
        index = line["at_clip"]

        if not 0 <= index < len(resolved):
            raise ValueError(
                f"line {line['line']} targets unknown clip {index}"
            )

        if resolved[index] == 1.0:
            continue

        start, end = source_ranges[index]

        if start < line["source_end"] and line["source_start"] < end:
            resolved[index] = 1.0
            locked.append(index)

    return resolved, locked


def resolve_ramps(ramps, speeds, count):
    """Merge optional mean speeds before music timing and reject ambiguous overrides."""
    from clipflow.contracts.retiming import IndexedRamp

    rates = resolve_speeds(speeds, count)
    curves = {}
    for row in ramps or ():
        curve = IndexedRamp.model_validate(row)
        i = curve.clip
        if i >= count or i in curves:
            raise ValueError(f"Unknown or duplicate ramp clip {i}")
        if curve.speed is not None:
            if speeds and speeds[i] is not None and rates[i] != curve.speed:
                raise ValueError(f"Conflicting speeds for clip {i}")
            rates[i] = curve.speed
        curves[i] = curve
    return rates, curves


def ramp_map(clip, ramp):
    """Scale Bézier handles to the actual source and timeline spans after timing."""
    from clipflow.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap

    duration = clip["timeline_end"] - clip["timeline_start"]
    start, end = clip["source_start"], clip["source_end"]
    mean = (end - start) / duration
    return TimeMap((
        TimeKeyframe(0, start, outgoing=TimeHandle(mean * ramp.entry)),
        TimeKeyframe(duration, end, incoming=TimeHandle(mean * ramp.exit)),
    ))


def attach_ramp(clip, ramp):
    """Replace the constant rate without changing either interval."""
    from clipflow.contracts.plan import TimelineClip

    data = dict(clip, time_map=ramp_map(clip, ramp), speed=1.0, interpolation=ramp.interpolation)
    return TimelineClip.model_validate(data).model_dump(mode="json")


def apply_ramps(plan, ramps):
    """Fit optional catalog accents inside selected intervals, keeping dialogue untouched."""
    from clipflow.contracts.plan import TimelineClip

    clips = list(plan.clips)
    for i, ramp in enumerate(ramps):
        if ramp is None:
            continue
        clip = clips[i]
        if any(
            line.timeline_start < clip.timeline_end
            and clip.timeline_start < max(line.timeline_start, plan.music_start) + line.source_end - line.source_start
            for line in plan.dialogue_overlays
        ):
            continue
        data = clip.model_dump()
        if ramp.speed is not None:
            span = clip.clip_duration * ramp.speed
            margin = (clip.source_end - clip.source_start - span) / 2
            if margin < -0.0005:
                raise ValueError(f"Ramp {i} exceeds available source span")
            data.update(source_start=clip.source_start + max(0, margin),
                        source_end=clip.source_end - max(0, margin))
        clips[i] = TimelineClip.model_validate(attach_ramp(data, ramp))
    return plan.model_copy(update={"clips": clips})


def draft_plan(plan):
    """Keep frame timing but disable synthesis for an intermediate preview."""
    if not any(getattr(c, "interpolation", "off") != "off" for c in plan.clips):
        return plan
    return plan.model_copy(update={"clips": [c.model_copy(update={"interpolation": "off"}) for c in plan.clips]})


def expand_retiming(retiming: list[dict], count: int) -> Tuple[List[float], List[dict]]:
    """Expand sparse timing overrides in shot order with a single owner per clip."""
    from clipflow.contracts.retiming import ClipSpeed, IndexedRamp

    rates = [1.0] * count
    curves = []
    seen = set()
    for row in retiming:
        if not isinstance(row, dict):
            raise ValueError("Each retiming entry needs a clip and speed or curve")
        if "interpolation" in row and row.get("speed") is not None and not {"entry", "exit"}.intersection(row):
            # A constant slope still needs a time map to reach the interpolator.
            row = dict(row, entry=1.0, exit=1.0)
        if "entry" in row or "exit" in row:
            change = IndexedRamp.model_validate(row)
            curves.append(change.model_dump())
        else:
            change = ClipSpeed.model_validate(row)
        i = change.clip
        if i >= count or i in seen:
            raise ValueError(f"Unknown or duplicate retiming clip {i}")
        rates[i] = change.speed if change.speed is not None else 1.0
        seen.add(i)
    return rates, curves
