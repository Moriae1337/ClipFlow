"""Compile scalar curves to editable linear points on a discrete timebase."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite

import numpy as np

from clipflow.contracts.scalar_curve import ScalarCurve


def sample_track(samples: list[float], fps: Fraction, tolerance: float) -> LinearTrack:
    """Fit visible samples on a millisecond clock, bracketing fractional frame times."""
    if not samples or not 1 <= fps <= 240 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid frame samples, rate or tolerance.")
    times = np.arange(len(samples)) * float(1000 / fps)
    reference = np.asarray(samples, dtype=float)
    if not np.isfinite(reference).all():
        raise ValueError("Expected finite samples.")
    points = {0: samples[0], round(len(samples) * 1000 / fps): samples[-1]}
    while True:
        ordered = tuple(sorted(points.items()))
        errors = np.abs(np.interp(times, *zip(*ordered)) - reference)
        worst = int(errors.argmax())
        error = float(errors[worst])
        if error <= tolerance:
            return LinearTrack(ordered, error, worst)
        t = worst * 1000 / fps
        # Flat across the two nearest ticks, even for a one-frame flash at 29.97 fps.
        add = {int(t): samples[worst], ceil(t): samples[worst]}
        if add.keys() <= points.keys():
            return LinearTrack(ordered, error, worst, "time_resolution")
        if len(points.keys() | add.keys()) > 128:
            return LinearTrack(ordered, error, worst, "key_budget")
        points.update(add)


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
