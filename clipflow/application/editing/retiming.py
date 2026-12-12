"""Playback speed policies for agent-directed editing."""

import math
from typing import List, Optional, Sequence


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
