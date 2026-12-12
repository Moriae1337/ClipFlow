"""Derive advisory registration and local activity evidence within one shot."""

import numpy as np


def surrounding_error(residual, area):
    """Measure the ring extending half a box size beyond the fixed rectangle."""
    y, x = area
    dy, dx = max(1, (y.stop - y.start) // 2), max(1, (x.stop - x.start) // 2)
    outer = residual[max(0, y.start - dy) : y.stop + dy, max(0, x.start - dx) : x.stop + dx]
    inner = residual[area]
    count = outer.size - inner.size
    if not count:
        return None
    return float((outer.sum(dtype=np.float64) - inner.sum(dtype=np.float64)) / count)


def _spread(values):
    center = float(np.median(values))
    return center, float(np.median(abs(np.asarray(values) - center)))


def review_registration(rows):
    """Flag speed outliers and withhold evidence on weak registration pairs in place."""
    reliable = [r for r in rows if r["registered"]]
    if len(reliable) < 5:
        return
    speed, spread = _spread([r["speed_px_s"] for r in reliable])
    response, _ = _spread([r["translation_response"] for r in reliable])
    # Keep a one-pixel jitter allowance even when the shot is perfectly stationary.
    limit = speed + max(6 * spread, float(np.median([1 / r["step_s"] for r in reliable])))
    for i, r in enumerate(rows):
        if r["speed_px_s"] > limit:
            r["interpolation_review"] = True
        if r["translation_response"] < response / 3:
            r.update(registered=False, interpolation_review=True, acceleration_px_s2=None)
            if "mouth_activity" in r:
                r["mouth_activity"] = None
            if i + 1 < len(rows):
                rows[i + 1]["acceleration_px_s2"] = None


def review_activity(rows):
    """Reject motion shared with the surrounding area while preserving unknowns."""
    for row in rows:
        if "mouth_activity" not in row:
            continue
        ring = row["surround_mae"]
        if ring is None:
            row["mouth_activity"] = None
        elif row["mouth_activity"] is not None:
            threshold = max(10.0, 2 * row["mae"], 1.5 * ring)
            row.update(activity_threshold=threshold, mouth_activity=row["mouth_mae"] > threshold)
