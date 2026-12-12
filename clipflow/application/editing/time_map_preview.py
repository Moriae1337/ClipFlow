"""Prepare time-map graph data independently of the presentation format."""

from dataclasses import dataclass
from typing import Tuple

from clipflow.contracts.time_map import TimeMap


@dataclass(frozen=True)
class TimeMapPoint:
    """Pair clip-local and source seconds with playback speeds on either side."""

    at: float
    source: float
    incoming_speed: float
    outgoing_speed: float


def preview_time_map(curve: TimeMap, samples: int = 120) -> Tuple[TimeMapPoint, ...]:
    """Sample a time map for graph inspection.

    :param samples: Number of uniform intervals before adding exact key times.
    :returns: Points in time order, including both endpoints and every keyframe.
    :raises ValueError: If the interval count is not a positive integer.
    """
    if type(samples) is not int or samples <= 0:
        raise ValueError("Sample count must be a positive integer.")

    start = curve.keyframes[0].at
    duration = curve.keyframes[-1].at - start
    times = {start + duration * (i / samples) for i in range(samples)}
    times.update(k.at for k in curve.keyframes)

    return tuple(
        TimeMapPoint(
            at=t,
            source=curve.source_at(t),
            incoming_speed=curve.speed_at(t, "incoming"),
            outgoing_speed=curve.speed_at(t, "outgoing"),
        )
        for t in sorted(times)
    )
