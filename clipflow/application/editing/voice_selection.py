"""Resolve source audio independently of the video timing solver."""

import math

from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy


def _finite(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _pair(value, name):
    if not isinstance(value, list) or len(value) != 2 or not all(_finite(t) and t >= 0 for t in value):
        raise ValueError(f"{name} must be two nonnegative finite seconds")
    return value


def _anchor(line):
    if "at_music" in line:
        if "at_clip" in line or "offset" in line:
            raise ValueError("choose either at_music or at_clip with optional offset")
        at = line["at_music"]
        if not _finite(at) or at < 0:
            raise ValueError("at_music must be finite, nonnegative song seconds")
        return dict(at_music=at)
    if type(line.get("at_clip")) is not int:
        raise ValueError("give at_clip as a whole number or at_music in song seconds")
    if "offset" in line:
        if not _finite(line["offset"]):
            raise ValueError("offset must be seconds relative to the clip start")
        return dict(relative_clip=line["at_clip"], offset=line["offset"])
    return dict(at_clip=line["at_clip"])


def _source(analysis, line, tail, gap):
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
        span = DialoguePhrasePolicy().span_for(analysis, tuple(range(first, last + 1)))
        text = span.text
        a = rows[first].words[0].start if rows[first].words else rows[first].start
        b = rows[last].words[-1].end if rows[last].words else rows[last].end
        if "padding" not in line:
            following = next((rows[i] for i in range(last + 1, len(rows)) if rows[i].text.strip()), None)
            next_start = math.inf
            if following is not None:
                next_start = following.words[0].start if following.words else following.start
            return text, span.start, max(span.end, min(b + tail, next_start - gap,
                                                       getattr(analysis, "duration", None) or math.inf))
    before, after = _pair(line.get("padding", [0, 0]), "padding")
    if not 0 <= a - before < b + after <= analysis.duration:
        raise ValueError("requested source span including padding falls outside the video")
    return text, a - before, b + after


def measure(analysis, selections, tail, gap):
    """Measure arbitrary selections without picture, music or placement dependencies."""
    result = []
    for i, selection in enumerate(selections):
        if not isinstance(selection, dict) or set(selection) - {"source", "text", "segments", "word_range", "padding"}:
            raise ValueError(f"selection {i}: give source or transcript fields only")
        text, a, b = _source(analysis, selection, tail, gap)
        result.append(dict(text=text, source_start=a, source_end=b, duration=b - a))
    return result


def resolve(analysis, lines, tail, gap):
    """Return exact voice spans, placement instructions and explicit mix overrides."""
    allowed = {"at_music", "at_clip", "offset", "source", "segments", "word_range", "padding", "gain", "duck_db",
               "transcript_id", "audio"}
    result = []
    for i, line in enumerate(lines):
        try:
            if not isinstance(line, dict):
                raise ValueError("give a dialogue selection object")
            unknown = set(line) - allowed - ({"text"} if "source" in line else set())
            if unknown:
                raise ValueError(f"unsupported field {sorted(unknown)[0]}")
            anchor = _anchor(line)
            if "audio" in line:
                if line["audio"] not in ("original", "isolated"):
                    raise ValueError("audio must be original or isolated")
                anchor["audio"] = line["audio"]
            text, a, b = _source(analysis, line, tail, gap)
            for key, low, high in (("gain", 0, 4), ("duck_db", -12, 0)):
                if key in line:
                    value = line[key]
                    if not _finite(value) or not low <= value <= high or (key == "gain" and value == 0):
                        raise ValueError(f"{key} outside supported range")
                    anchor[key] = value
            result.append(dict(line=i, **anchor, text=text, source_start=a, source_end=b, duration=b - a))
        except ValueError as exc:
            raise ValueError(f"line {i}: {exc}") from exc
    return result
