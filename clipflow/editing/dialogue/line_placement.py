"""Find and measure spoken lines in source time."""

import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from clipflow.core import processes
from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.files import fingerprint_source
from clipflow.editing.dialogue.voice_selection import measure
from clipflow.sound import transcripts

MIN_MEAN_WORD_PROBABILITY = 0.5
# Live 364ae26e: "大 ... 人の仇" had 10 s between its words; such a segment is glued from fragments.
MAX_WORD_GAP_SECONDS = 2.0
# A loop is long: "Line 111" or "あああ" can be speech, "おりゆうおりゆうおりゆう" is a Whisper loop.
_REPETITION_LOOP = re.compile(r"(.{1,4})\1{2,}")
MIN_LOOP_CHARS = 8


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


def _video_duration(path: Path) -> float:
    """Read source duration in seconds, skipping attached cover images."""
    result = processes.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,avg_frame_rate,duration:stream_disposition=attached_pic:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    try:
        data = json.loads(result.stdout)
        video = next(s for s in data["streams"] if s["codec_type"] == "video"
                     and not s.get("disposition", {}).get("attached_pic", 0))
        duration = video.get("duration")
        if duration in (None, "N/A"):
            duration = data.get("format", {}).get("duration")
        duration = float(duration)
        rate = Fraction(video["avg_frame_rate"])
        width, height = int(video["width"]), int(video["height"])
        if not math.isfinite(duration) or duration <= 0 or rate <= 0 or min(width, height) <= 0:
            raise ValueError("Invalid video metadata")
        return duration
    except (KeyError, TypeError, ValueError, ZeroDivisionError, StopIteration) as error:
        raise ValueError("Missing or invalid video duration, FPS or dimensions") from error


def find_lines(video: Path | str, start: float, end: float, *, catalog: Path | str,
               include_details: bool = False, selections: list[dict] | None = None,
               inspect_audio: bool = False) -> dict[str, Any]:
    """List transcript lines of a source range: index, spoken time, text and whether its timing is reliable.

    Args:
        selections: Optional exact excerpts to measure independently of a cut.
        inspect_audio: Measure speech activity and word levels for short selections.

    Raises:
        ValueError: The range is empty or a transcript selection cannot be resolved.
    """
    if not end > start:
        raise ValueError("end must be after start")
    video, catalog = Path(video), Path(catalog)
    if video.resolve() == catalog.resolve():
        raise ValueError("Catalog destination must differ from the source video")
    source_id = fingerprint_source(video)
    with transcripts.open_transcripts(catalog) as database:
        revision, analysis = transcripts.transcript_snapshot(database, source_id)
        if analysis is None and not selections:
            analysis = transcripts.transcribe_document(video)
            transcripts.validate_transcript(analysis)
            if fingerprint_source(video) != source_id:
                raise ValueError("Source changed during transcription")
            revision = transcripts.save_transcript(database, source_id, analysis)
    if analysis is None:
        if not selections or not all(isinstance(row, dict) and "source" in row for row in selections):
            raise ValueError(f"{video.name} has no transcript; use source bounds or request prepare_audio lines first")
        analysis = SpeechAnalysis(file_path=str(video), duration=_video_duration(video), segments=[])
    broken = _unreliable_segments(analysis)
    lines = []
    for index, segment in enumerate(analysis.segments):
        a = segment.words[0].start if segment.words else segment.start
        b = segment.words[-1].end if segment.words else segment.end
        if b > start and a < end and segment.text.strip():
            lines.append(dict(line=index, start=round(a, 2), end=round(b, 2), text=segment.text.strip(),
                              reliable=index not in broken))
    result: dict[str, Any] = dict(range=[start, end], lines=lines)
    if selections is not None:
        result.update(transcript_id=revision, selections=measure(analysis, selections))
    if inspect_audio:
        from clipflow.sound.speech_levels import inspect_delivery

        reports = inspect_delivery(Path(video), analysis, selections or [], result.get("selections", []))
        if fingerprint_source(video) != source_id:
            raise ValueError("Source changed during audio inspection")
        for span, report in zip(result["selections"], reports):
            span["delivery"] = report
    if include_details:
        result["transcript_id"] = revision
        singles = [dict(segments=[row["line"]]) for row in lines]
        for row, span in zip(lines, measure(analysis, singles)):
            index = cast(int, row["line"])
            row["words"] = [dict(index=i, word=w.word, start=w.start, end=w.end)
                            for i, w in enumerate(analysis.segments[index].words)]
            row.update(
                timing_basis="words" if analysis.segments[index].words else "segment",
                unreliable_reason=broken.get(index),
                single_line={key: round(span[key], 6) for key in ("source_start", "source_end", "duration")},
            )
    return result
