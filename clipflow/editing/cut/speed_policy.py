"""Playback speed policies for agent-directed editing."""

from typing import Collection, List, Sequence, Tuple


def protect_dialogue_speeds(speeds: Sequence[float], source_ranges: Sequence[Tuple[float, float]],
                            lines: Sequence[dict], curves: Collection[int] = ()) -> Tuple[List[float], List[int]]:
    """Restore normal playback where assigned dialogue overlaps the kept source range.

    Returns:
        Effective rates and locked clips in correction order, with curve-only locks last.
    """
    if len(speeds) != len(source_ranges):
        raise ValueError("Expected one speed per source range")
    rates = list(speeds)
    locked, curve_only = [], []
    for line in lines:
        if "at_clip" not in line:
            continue
        i = line["at_clip"]
        if not 0 <= i < len(rates):
            raise ValueError(f"line {line['line']} targets unknown clip {i}")
        start, end = source_ranges[i]
        if start < line["source_end"] and line["source_start"] < end:
            if rates[i] != 1.0:
                rates[i] = 1.0
                locked.append(i)
            elif i in curves and i not in locked and i not in curve_only:
                curve_only.append(i)
    return rates, locked + curve_only


def ramp_map(clip, ramp):
    """Scale Bézier handles to the actual source and timeline spans after timing."""
    from clipflow.core.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap

    duration = clip["timeline_end"] - clip["timeline_start"]
    start, end = clip["source_start"], clip["source_end"]
    mean = (end - start) / duration
    return TimeMap((
        TimeKeyframe(0, start, outgoing=TimeHandle(mean * ramp.entry)),
        TimeKeyframe(duration, end, incoming=TimeHandle(mean * ramp.exit)),
    ))


def attach_ramp(clip, ramp):
    """Replace the constant rate without changing either interval."""
    from clipflow.core.contracts.plan import TimelineClip

    data = dict(clip, time_map=ramp_map(clip, ramp), speed=1.0, interpolation=ramp.interpolation)
    return TimelineClip.model_validate(data).model_dump(mode="json")


def expand_retiming(retiming: list[dict], count: int):
    """Expand sparse timing overrides in shot order with a single owner per clip."""
    from clipflow.core.contracts.retiming import ClipSpeed, IndexedRamp

    rates = [1.0] * count
    curves = {}
    seen = set()
    for row in retiming:
        if not isinstance(row, dict):
            raise ValueError("Each retiming entry needs a clip and speed or curve")
        if "interpolation" in row and row.get("speed") is not None and not {"entry", "exit"}.intersection(row):
            # A constant slope still needs a time map to reach the interpolator.
            row = dict(row, entry=1.0, exit=1.0)
        if "entry" in row or "exit" in row:
            change: IndexedRamp | ClipSpeed = IndexedRamp.model_validate(row)
            curves[change.clip] = change
        else:
            change = ClipSpeed.model_validate(row)
        i = change.clip
        if i >= count or i in seen:
            raise ValueError(f"Unknown or duplicate retiming clip {i}")
        rates[i] = change.speed if change.speed is not None else 1.0
        seen.add(i)
    return rates, curves
