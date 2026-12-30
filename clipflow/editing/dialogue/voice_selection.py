"""Measure exact or padded excerpts in source seconds."""

import math

from clipflow.core.contracts.sound.speech import END_PADDING_SECONDS, START_PADDING_SECONDS, SpeechAnalysis

LINE_TAIL_SECONDS = 0.5
NEXT_WORD_GAP = 0.05


def _padded_span(analysis: SpeechAnalysis, first: int, last: int, start: float, end: float) -> tuple[float, float]:
    """Return source seconds of segments `first`-`last`, padded without crossing their neighbors."""
    rows = analysis.segments
    previous_end = rows[first - 1].end if first else 0.0
    next_start = rows[last + 1].start if last + 1 < len(rows) else analysis.duration
    start_pad = min(START_PADDING_SECONDS, max(0.0, start - previous_end) / 2)
    end_pad = min(END_PADDING_SECONDS, max(0.0, next_start - end) / 2)
    return max(0.0, start - start_pad), min(analysis.duration, end + end_pad)


def _is_number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _pair(value: object, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 2 or not all(_is_number(t) and t >= 0 for t in value):
        raise ValueError(f"{name} must be two nonnegative finite seconds")
    return value


def _source(analysis: SpeechAnalysis, line: dict) -> tuple[str, float, float]:
    if "source" in line:
        if any(key in line for key in ("segments", "word_range", "padding")):
            raise ValueError("source is exact and excludes segments, word_range and padding")
        a, b = _pair(line["source"], "source")
        text = line.get("text", "")
        if not isinstance(text, str) or not 0 <= a < b <= analysis.duration:
            raise ValueError("give an increasing source interval inside the video and optional text")
        return text, a, b
    segments = line.get("segments")
    if (not isinstance(segments, list) or not 1 <= len(segments) <= 2
            or any(type(i) is not int for i in segments)):
        raise ValueError("give segments [first, last] as whole numbers")
    first, last = segments[0], segments[-1]
    if not 0 <= first <= last < len(analysis.segments):
        raise ValueError(f"segments {first}-{last} are not in the transcript")
    rows = analysis.segments
    if "word_range" in line:
        pair = line["word_range"]
        words = rows[first].words
        if (first != last or not isinstance(pair, list) or len(pair) != 2
                or any(type(i) is not int for i in pair) or not 0 <= pair[0] < pair[1] <= len(words)):
            raise ValueError("word_range needs a single segment and valid [first, stop) word indexes")
        selected = words[pair[0]:pair[1]]
        a, b = selected[0].start, selected[-1].end
        text = " ".join(w.word.strip() for w in selected)
    else:
        text = " ".join(row.text.strip() for row in rows[first:last + 1])
        a = rows[first].words[0].start if rows[first].words else rows[first].start
        b = rows[last].words[-1].end if rows[last].words else rows[last].end
        if "padding" not in line:
            start, end = _padded_span(analysis, first, last, a, b)
            following = next((rows[i] for i in range(last + 1, len(rows)) if rows[i].text.strip()), None)
            next_start = math.inf
            if following is not None:
                next_start = following.words[0].start if following.words else following.start
            tail = min(b + LINE_TAIL_SECONDS, next_start - NEXT_WORD_GAP, analysis.duration)
            return text, start, max(end, tail)
    before, after = _pair(line.get("padding", [0, 0]), "padding")
    if not 0 <= a - before < b + after <= analysis.duration:
        raise ValueError("requested source span including padding falls outside the video")
    return text, a - before, b + after


def measure(analysis: SpeechAnalysis, selections: list[dict]) -> list[dict]:
    """Measure arbitrary selections without picture, music or placement dependencies."""
    result = []
    for i, selection in enumerate(selections):
        if not isinstance(selection, dict) or set(selection) - {"source", "text", "segments", "word_range", "padding"}:
            raise ValueError(f"selection {i}: give source or transcript fields only")
        text, a, b = _source(analysis, selection)
        result.append(dict(text=text, source_start=a, source_end=b, duration=b - a))
    return result
