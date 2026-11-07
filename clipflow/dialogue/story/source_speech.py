"""Measure how much of a source shot carries audible speech other than the played lines."""

from typing import Sequence


def source_speech_fraction(
    start: float,
    end: float,
    speech: Sequence[tuple[float, float]],
    exempt: Sequence[tuple[float, float]] = (),
) -> float:
    """Return the share of ``[start, end)`` covered by speech outside ``exempt`` spans.

    :param speech: Transcript segment spans in source seconds; overlaps are merged.
    :param exempt: Source spans of lines the edit itself plays, so sync shots count as quiet.
    :returns: A rounded fraction from 0 to 1.
    """
    merged: list[list[float]] = []
    for a, b in sorted(speech):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    covered = 0.0
    for a, b in merged:
        lo, hi = max(start, a), min(end, b)
        if hi > lo:
            own = sum(max(0.0, min(hi, y) - max(lo, x)) for x, y in exempt)
            covered += max(0.0, hi - lo - own)
    return round(min(1.0, covered / (end - start)), 2) if end > start else 0.0
