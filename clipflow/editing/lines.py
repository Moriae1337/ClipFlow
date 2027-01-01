"""Find spoken lines in source time."""

import re
from pathlib import Path
from typing import Any

from clipflow.core.files import fingerprint_source
from clipflow.sound.speech import transcripts
from clipflow.sound.speech.transcripts import SpeechAnalysis

MIN_MEAN_WORD_PROBABILITY = 0.5
# A segment with ten seconds between its words turned out to be glued from fragments.
MAX_WORD_GAP_SECONDS = 2.0
# Whisper can loop on a short pattern, as in "abcabcabc". A short repeat such as "aaa" can be real speech.
_REPETITION_LOOP = re.compile(r"(.{1,4})\1{2,}")
MIN_LOOP_CHARS = 8

START_PADDING_SECONDS = 0.12
END_PADDING_SECONDS = 0.18
LINE_TAIL_SECONDS = 0.5
NEXT_WORD_GAP = 0.05


def _unreliable_segments(analysis: SpeechAnalysis) -> dict[int, str]:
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


def _cut_span(analysis: SpeechAnalysis, index: int, start: float, end: float) -> dict[str, float]:
    """Pad one line for a cut in source seconds, without reaching into its neighbors."""
    rows = analysis.segments
    previous_end = rows[index - 1].end if index else 0.0
    next_start = rows[index + 1].start if index + 1 < len(rows) else analysis.duration
    first = max(0.0, start - min(START_PADDING_SECONDS, max(0.0, start - previous_end) / 2))
    last = min(analysis.duration, end + min(END_PADDING_SECONDS, max(0.0, next_start - end) / 2))
    # A recognized last word often ends early, so keep its tail up to the next spoken line.
    following = next((row for row in rows[index + 1:] if row.text.strip()), None)
    limit = analysis.duration
    if following is not None:
        limit = min(limit, (following.words[0].start if following.words else following.start) - NEXT_WORD_GAP)
    last = max(last, min(end + LINE_TAIL_SECONDS, limit))
    return dict(source_start=round(first, 6), source_end=round(last, 6), duration=round(last - first, 6))


def find_lines(video: Path, start: float, end: float, *, catalog: Path, include_details: bool = False) -> dict[str, Any]:
    """List transcript lines of a source range: index, spoken time, text and whether its timing is reliable.

    The first request for a video transcribes it and keeps the transcript in `catalog`.

    Args:
        include_details: Add word times, the reason a line is unreliable and padded bounds for cutting it.

    Raises:
        ValueError: The range is empty or the video changed while it was transcribed.
    """
    if not end > start:
        raise ValueError("end must be after start")
    if video.resolve() == catalog.resolve():
        raise ValueError("Catalog destination must differ from the source video")
    source_id = fingerprint_source(video)
    with transcripts.open_transcripts(catalog) as database:
        revision, analysis = transcripts.transcript_snapshot(database, source_id)
        if analysis is None:
            analysis = transcripts.transcribe_document(video)
            transcripts.validate_transcript(analysis)
            if fingerprint_source(video) != source_id:
                raise ValueError("Source changed during transcription")
            revision = transcripts.save_transcript(database, source_id, analysis)
    broken = _unreliable_segments(analysis)
    lines: list[dict[str, Any]] = []
    for index, segment in enumerate(analysis.segments):
        a = segment.words[0].start if segment.words else segment.start
        b = segment.words[-1].end if segment.words else segment.end
        if b <= start or a >= end or not segment.text.strip():
            continue
        row = dict(line=index, start=round(a, 2), end=round(b, 2), text=segment.text.strip(), reliable=index not in broken)
        if include_details:
            row.update(
                words=[dict(index=i, word=w.word, start=w.start, end=w.end) for i, w in enumerate(segment.words)],
                timing_basis="words" if segment.words else "segment",
                unreliable_reason=broken.get(index),
                single_line=_cut_span(analysis, index, a, b),
            )
        lines.append(row)
    result: dict[str, Any] = dict(range=[start, end], lines=lines)
    if include_details:
        result["transcript_id"] = revision
    return result
