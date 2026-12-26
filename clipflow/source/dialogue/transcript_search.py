"""Measure speech coverage and flag unreliable segments of saved transcripts."""

import re
from typing import Iterator, Sequence

from clipflow.core.contracts.sound.speech import SpeechAnalysis


def speech_intervals(
    start: float,
    end: float,
    speech: Sequence[tuple[float, float]],
    exempt: Sequence[tuple[float, float]] = (),
) -> Iterator[tuple[float, float]]:
    """Yield disjoint speech intervals in source seconds inside `[start, end)`, excluding played lines."""
    merged: list[tuple[float, float]] = []
    for a, b in sorted((max(start, a), min(end, b)) for a, b in speech if a < end and b > start):
        if merged and a <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], b)
        elif a < b:
            merged.append((a, b))
    played = sorted(exempt)
    for a, b in merged:
        for x, y in played:
            if x >= b:
                break
            if y <= a or y <= x:
                continue
            if a < x:
                yield a, x
            a = y
        if a < b:
            yield a, b


def source_speech_fraction(
    start: float,
    end: float,
    speech: Sequence[tuple[float, float]],
    exempt: Sequence[tuple[float, float]] = (),
) -> float:
    """Return the share of `[start, end)` covered by speech outside `exempt` spans.

    Args:
        speech: Transcript segment spans in source seconds; overlaps are merged.
        exempt: Source spans of lines the edit itself plays, so sync shots count as quiet.

    Returns:
        A rounded fraction from 0 to 1.
    """
    covered = sum(b - a for a, b in speech_intervals(start, end, speech, exempt))
    return round(min(1.0, covered / (end - start)), 2) if end > start else 0.0


MIN_MEAN_WORD_PROBABILITY = 0.5
# Live 364ae26e: "大 ... 人の仇" had 10 s between its words; such a segment is glued from fragments.
MAX_WORD_GAP_SECONDS = 2.0
# A loop is long: "Line 111" or "あああ" can be speech, "おりゆうおりゆうおりゆう" is a Whisper loop.
_REPETITION_LOOP = re.compile(r"(.{1,4})\1{2,}")
MIN_LOOP_CHARS = 8


def unreliable_segments(analysis: SpeechAnalysis) -> dict[int, str]:
    """Return segment index -> reason for segments a model should not read as speech.

    Reasons are `low_confidence`, `broken_timing` and `repetition_loop`.
    """
    reasons: dict[int, str] = {}
    for index, segment in enumerate(analysis.segments):
        words, text = segment.words, "".join(segment.text.split())
        if words and sum(w.probability for w in words) / len(words) < MIN_MEAN_WORD_PROBABILITY:
            reasons[index] = "low_confidence"
        elif any(b.start - a.end > MAX_WORD_GAP_SECONDS for a, b in zip(words, words[1:])):
            reasons[index] = "broken_timing"
        elif any(len(m.group(0)) >= MIN_LOOP_CHARS for m in _REPETITION_LOOP.finditer(text)):
            reasons[index] = "repetition_loop"
    return reasons
