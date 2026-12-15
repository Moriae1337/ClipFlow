"""Select local stereo evidence on an absolute sample clock."""

import math

import numpy as np


def context_bounds(start: float, end: float, rate: int) -> tuple[int, int]:
    """Return sample bounds covering the 2 s buildup, centered gate and peak neighborhoods."""
    hop = rate // 50
    return max(0, math.floor(start * 50) - 110) * hop, (math.ceil(end * 50) + 60) * hop


def _anchor(pcm, index, hop):
    """Resolve an entry from digital silence, otherwise keep the RMS frame boundary."""
    if index >= 2 * hop and not pcm[index - 2 * hop:index - hop].any():
        active = np.flatnonzero(pcm[index - hop:index + hop].any(axis=1))
        if active.size:
            return int(index - hop + active[0])
    return index


def select_context(raw, pcm, origin, rate, start, end):
    """Filter classified events before ranking, retaining intersecting quiet intervals.

    :param origin: First decoded sample on the song clock.
    :param start: Inclusive requested song second.
    :param end: Exclusive requested song second.
    """
    hop = rate // 50
    frames = len(pcm) // hop
    stop = (origin + frames * hop) / rate
    if min(stop, end) <= start:
        raise ValueError("No complete music frames in the requested range.")

    def points(rows):
        for row in rows:
            index = round(row["at"] * 50) * hop
            sample = origin + _anchor(pcm, index, hop)
            at = sample / rate
            if start <= at < end:
                yield dict(row, at=at, sample=sample, grid_at=(origin + index) / rate,
                           support=index >= 20 * hop and index <= (frames - 20) * hop)

    drops = list(points(raw["drops"]))
    for row in drops:
        row["relative_strength"] = row["score"] / drops[0]["score"]
    pauses = []
    for pause in raw["pauses"]:
        a, b = ((origin + round(pause[k] * 50) * hop) / rate for k in ("start", "end"))
        if a < end and b > start:
            pauses.append(dict(start=a, end=b, crosses_start=a < start, crosses_end=b > end,
                               open_left=a == origin / rate and origin > 0, open_right=b == stop))
    return dict(
        attacks=list(points(raw["attacks"])), drops=drops[:10], pauses=pauses,
        decoded_end=min(stop, end), range=[start, end],
        context=dict(detector="stereo-rms-v1", rate=rate, hop=hop,
                     analyzed=[origin / rate, stop], file_start=origin == 0,
                     short_decode=origin + len(pcm) < context_bounds(start, end, rate)[1],
                     omitted_drops=max(0, len(drops) - 10)),
        note="Song seconds. Rank within request. Thresholds depend on analyzed context. "
             "Support requires 400 ms on both sides. A short decode may indicate EOF.",
    )
