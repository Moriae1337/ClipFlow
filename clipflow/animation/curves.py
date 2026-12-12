"""Compile scalar curves to editable linear points on a discrete timebase."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

import numpy as np

from clipflow.contracts.scalar_curve import ScalarCurve


@dataclass(frozen=True)
class LinearTrack:
    """Report measured frame-start fidelity for a hypothetical linear decoder."""

    points: tuple[tuple[int, float], ...]
    max_error: float
    worst_frame: int
    issue: str = ""


def linearize(
    curve: ScalarCurve,
    frames: int,
    fps: Fraction,
    *,
    ticks_per_second: int = 1000,
    tolerance: float = 0.01,
    budget: int = 128,
) -> LinearTrack:
    """Insert points at worst deviations, retaining all original key values.

    Times are clip-relative ticks. Error is in parameter units, measured at
    visible frame starts only. An issue means the caller must not export.
    """
    if type(frames) is not int or not 1 <= frames <= 1_000_000 or fps <= 0:
        raise ValueError("Expected a positive frame rate and 1 to 1000000 frames.")
    if type(ticks_per_second) is not int or ticks_per_second <= 0:
        raise ValueError("Expected a positive integer tick rate.")
    if type(budget) is not int or not 2 <= budget <= 4096 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid linear key budget or tolerance.")
    if any(k.hold for k in curve.keys):
        raise ValueError("Hold segments require a discrete adapter.")
    duration = Fraction(frames * ticks_per_second) / fps
    points = {round(Fraction(str(k.at)) * duration): k.value for k in curve.keys}
    if len(points) != len(curve.keys):
        raise ValueError("Multiple source keys occupy the same target tick.")
    times = np.arange(frames) * float(duration / frames)
    reference = np.fromiter((curve.value_at(i / frames) for i in range(frames)), dtype=float)
    while True:
        ordered = tuple(sorted(points.items()))
        ticks, values = zip(*ordered)
        errors = np.abs(np.interp(times, ticks, values) - reference)
        worst = int(errors.argmax())
        error = float(errors[worst])
        if not isfinite(error):
            raise ValueError("Non-finite curve sample.")
        if len(points) <= budget and error <= tolerance:
            return LinearTrack(ordered, error, worst)
        if len(points) >= budget:
            return LinearTrack(ordered, error, worst, "key_budget")
        tick = round(worst * duration / frames)
        if tick in points:
            return LinearTrack(ordered, error, worst, "time_resolution")
        # Inserting a value computed before rounding introduces another timing error.
        points[tick] = curve.value_at(float(tick / duration))
