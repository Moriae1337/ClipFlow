"""Time spoken lines and their words on the edit."""

from __future__ import annotations

import math

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.source.dialogue.transcript_search import unreliable_segments


def spoken_spans(transcript: dict) -> list[tuple[float, float]]:
    """Return source spans of words in reliable segments; a segment without words counts whole.

    Two broken segments spanned 31 s of silence, so half of a 2-minute
    source looked like talking and every plan was rejected.
    """
    hidden = set(unreliable_segments(SpeechAnalysis.model_validate(transcript)))
    spans: list[tuple[float, float]] = []
    for index, segment in enumerate(transcript["segments"]):
        if index in hidden:
            continue
        words = segment.get("words") or []
        spans.extend((w["start"], w["end"]) for w in words) if words else spans.append(
            (segment["start"], segment["end"])
        )
    return spans


def quiet_spans(spans: list, speech, min_hold: float) -> list:
    """Cut original speech out of safe spans; keep only pieces long enough for one cut.

    Args:
        speech: Transcript segment spans in source seconds.
    """
    pieces = []
    for start, end in spans:
        cursor = start
        for a, b in sorted(speech):
            if b <= cursor or a >= end:
                continue
            if a - cursor > min_hold:
                pieces.append((cursor, a))
            cursor = max(cursor, b)
        if end - cursor > min_hold:
            pieces.append((cursor, end))
    return pieces


def _voice_window(voice: dict, origin: float) -> tuple[float, float]:
    """Match the renderer's millisecond adelay, independent of picture speed."""
    start = round(max(0.0, voice["at"] - origin) * 1000) / 1000
    return start, start + (voice["source_end"] - voice["source_start"])


def caption_words(analysis: SpeechAnalysis, lines: list[dict], voices: list[dict],
                  music_start: float, music_end: float) -> list[dict]:
    """Return word evidence in placement order, with source and preview seconds.

    Args:
        lines: Original segment selections indexed by each placement's line number.
        voices: Placed original-source spans before display rounding or stem extraction.
    """
    unreliable = unreliable_segments(analysis)
    windows = [_voice_window(v, music_start) for v in voices]
    result: list[dict] = []
    for i, voice in enumerate(voices):
        start, stop = windows[i]
        limit = min(stop, music_end - music_start)
        request = lines[voice["line"]]
        words, notes = [], []
        if any(j != i and max(start, a) < min(limit, b) - 1e-9
               for j, (a, b) in enumerate(windows)):
            notes.append("overlapping_voices")
        if limit < stop - 1e-9:
            notes.append("truncated_voice")
        if "source" in request:
            result.append(dict(words=[], word_warnings=notes + ["manual_source"]))
            continue
        selection = request["segments"]
        for segment in range(selection[0], selection[-1] + 1):
            tokens = analysis.segments[segment].words
            if not tokens:
                notes.append(f"missing_words:{segment}")
            reason = unreliable.get(segment)
            if reason:
                notes.append(f"unreliable_segment:{segment}:{reason}")
            for index, token in enumerate(tokens):
                if "word_range" in request and not request["word_range"][0] <= index < request["word_range"][1]:
                    continue
                flags = []
                if reason:
                    flags.append("unreliable_segment")
                if not token.word.strip():
                    flags.append("empty_word")
                a, b = token.start, token.end
                left = right = None
                if not (math.isfinite(a) and math.isfinite(b)) or b < a:
                    flags.append("invalid_timing")
                else:
                    if a == b:
                        flags.append("zero_duration")
                    x = start + (a - voice["source_start"])
                    y = start + (b - voice["source_start"])
                    if x < start - 1e-9 or y > limit + 1e-9:
                        flags.append("clipped_word")
                    if max(start, x) < min(limit, y) or (a == b and start <= x < limit):
                        left, right = round(max(start, x), 9), round(min(limit, y), 9)
                    else:
                        flags.append("outside_voice")
                words.append(dict(segment=segment, index=index, word=token.word,
                                  source_start=a if math.isfinite(a) else None,
                                  source_end=b if math.isfinite(b) else None,
                                  preview_start=left, preview_end=right, warnings=flags))
        result.append(dict(words=words, word_warnings=notes))
    return result
