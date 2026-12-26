"""Choose source voice excerpts and prepare their audio."""

import math
import wave
from pathlib import Path
from uuid import uuid4

from clipflow.core import processes
from clipflow.core.contracts.sound.speech import END_PADDING_SECONDS, START_PADDING_SECONDS
from clipflow.editing.dialogue.speech_review import is_number


def _padded_span(analysis, first, last):
    """Return source seconds of segments `first`-`last`, padded without crossing their neighbors."""
    rows = analysis.segments
    start = rows[first].words[0].start if rows[first].words else rows[first].start
    end = rows[last].words[-1].end if rows[last].words else rows[last].end
    previous_end = rows[first - 1].end if first else 0.0
    next_start = rows[last + 1].start if last + 1 < len(rows) else analysis.duration
    start_pad = min(START_PADDING_SECONDS, max(0.0, start - previous_end) / 2)
    end_pad = min(END_PADDING_SECONDS, max(0.0, next_start - end) / 2)
    return max(0.0, start - start_pad), min(analysis.duration, end + end_pad)


def _pair(value, name):
    if not isinstance(value, list) or len(value) != 2 or not all(is_number(t) and t >= 0 for t in value):
        raise ValueError(f"{name} must be two nonnegative finite seconds")
    return value


# Shown in the guide and in errors. Two edits spent 6 and 7 calls guessing these names.
LINE_FORMAT = (
    'Each line is {"segments": [first, last], "at_music": song_seconds} with line numbers from inspect_scene lines. '
    'Use "source": [start, end] in video seconds instead of segments for an exact span, and "at_clip": index with '
    'optional "offset" seconds instead of at_music. Optional: word_range, padding, gain, duck_db, audio, '
    'transcript_id, word_sync.'
)


def _anchor(line):
    if "word_sync" in line:
        if any(k in line for k in ("at_music", "at_clip", "offset", "source")):
            raise ValueError("word_sync requires segments and replaces at_music, at_clip and offset")
        if not isinstance(line.get("transcript_id"), str) or not line["transcript_id"].strip():
            raise ValueError("word_sync requires transcript_id from find_lines")
        return {}
    if "at_music" in line:
        if "at_clip" in line or "offset" in line:
            raise ValueError("choose either at_music or at_clip with optional offset")
        at = line["at_music"]
        if not is_number(at) or at < 0:
            raise ValueError("at_music must be finite, nonnegative song seconds")
        return dict(at_music=at)
    if type(line.get("at_clip")) is not int:
        raise ValueError("give at_clip as a whole number or at_music in song seconds")
    if "offset" in line:
        if not is_number(line["offset"]):
            raise ValueError("offset must be seconds relative to the clip start")
        return dict(relative_clip=line["at_clip"], offset=line["offset"])
    return dict(at_clip=line["at_clip"])


def _word_anchor(analysis, line, start, end):
    """Solve the excerpt start from one original word and an absolute song target."""
    sync = line["word_sync"]
    if not isinstance(sync, dict) or set(sync) - {"segment", "index", "at_music", "source_time"}:
        raise ValueError("word_sync expects segment, index, at_music and optional source_time")
    segment, index, target = sync.get("segment"), sync.get("index"), sync.get("at_music")
    selected = line["segments"]
    if type(segment) is not int or not selected[0] <= segment <= selected[-1]:
        raise ValueError("word_sync segment must be inside the selected segments")
    words = analysis.segments[segment].words
    first, stop = line.get("word_range", (0, len(words)))
    if type(index) is not int or not first <= index < stop:
        raise ValueError("word_sync index must identify a selected timed word")
    word = words[index]
    mark = sync.get("source_time", word.start)
    if not word.word.strip() or not is_number(mark) or not start <= word.start <= mark < word.end <= end:
        raise ValueError("word_sync needs a nonempty timed word and a source_time inside it")
    if not is_number(target) or target < 0:
        raise ValueError("word_sync at_music must be finite nonnegative song seconds")
    return dict(at_music=target - (mark - start),
                word_sync=dict(segment=segment, index=index, word=word.word, source_time=mark,
                               at_music=target, basis="source_time" if "source_time" in sync else "word_start"))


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
        text = " ".join(row.text.strip() for row in rows[first:last + 1])
        a = rows[first].words[0].start if rows[first].words else rows[first].start
        b = rows[last].words[-1].end if rows[last].words else rows[last].end
        if "padding" not in line:
            start, end = _padded_span(analysis, first, last)
            following = next((rows[i] for i in range(last + 1, len(rows)) if rows[i].text.strip()), None)
            next_start = math.inf
            if following is not None:
                next_start = following.words[0].start if following.words else following.start
            return text, start, max(end, min(b + tail, next_start - gap,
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
               "transcript_id", "audio", "word_sync"}
    result = []
    for i, line in enumerate(lines):
        try:
            if not isinstance(line, dict):
                raise ValueError("give a dialogue selection object")
            unknown = set(line) - allowed - ({"text"} if "source" in line else set())
            if unknown:
                raise ValueError(f"unsupported field {', '.join(sorted(unknown))}. {LINE_FORMAT}")
            if "segments" not in line and "source" not in line:
                raise ValueError(f"give segments or source. {LINE_FORMAT}")
            anchor = _anchor(line)
            if "audio" in line:
                if line["audio"] not in ("original", "isolated"):
                    raise ValueError("audio must be original or isolated")
                anchor["audio"] = line["audio"]
            text, a, b = _source(analysis, line, tail, gap)
            if "word_sync" in line:
                anchor.update(_word_anchor(analysis, line, a, b))
            for key, low, high in (("gain", 0, 4), ("duck_db", -12, 0)):
                if key in line:
                    value = line[key]
                    if not is_number(value) or not low <= value <= high or (key == "gain" and value == 0):
                        raise ValueError(f"{key} outside supported range")
                    anchor[key] = value
            result.append(dict(line=i, **anchor, text=text, source_start=a, source_end=b, duration=b - a))
        except ValueError as exc:
            raise ValueError(f"line {i}: {exc}") from exc
    return result


def export_moment_audio(source: Path, start: float, end: float, destination: Path) -> None:
    """Export the original audio on the full-transcription clock, retaining pauses."""
    processes.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-af",
            # Whisper indexes decoded PCM samples, including files with discontinuous packet timestamps.
            f"asetpts=N/SR/TB,atrim=start={start}:end={end},asetpts=PTS-STARTPTS",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(destination),
        ],
        check=True,
        capture_output=True,
    )
    with wave.open(str(destination), "rb") as audition:
        expected_frames = (end - start) * audition.getframerate()
        if audition.getnframes() <= 0 or abs(audition.getnframes() - expected_frames) > 2:
            raise ValueError("Audition duration does not match the complete source interval")


def prepare_assets(options, voices, directory: Path) -> dict:
    """Reuse identical excerpts within an attempt and preserve the selected source clock."""
    original: dict = {}
    isolated: dict = {}
    if len(options) != len(voices):
        raise ValueError("Every voice needs one source selection")
    for option, voice in zip(options, voices):
        target = original if voice.get("audio") == "original" else isolated
        target[option.cue_id] = option

    assets = {}
    if isolated:
        from clipflow.source.preparation import isolate_verified_dialogue_stems

        assets.update(isolate_verified_dialogue_stems(list(isolated.values()), directory))
    if original:
        folder = directory / f"original-{uuid4().hex}"
        folder.mkdir()
        for key, option in original.items():
            destination = folder / f"{key}.wav"
            export_moment_audio(Path(option.source_video_path), option.source_start, option.source_end, destination)
            assets[key] = dict(asset_path=str(destination), source_start=0,
                               source_end=option.source_end - option.source_start)
    return assets
