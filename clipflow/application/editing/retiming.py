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
