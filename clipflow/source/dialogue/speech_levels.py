"""Inspect source-clock speech activity and levels without moving recognition marks."""

from pathlib import Path

import numpy as np

from clipflow.core import processes

RATE = 16000
FRAME = RATE // 100


def _read(path, start, end):
    # Match transcription's decoded samples even across discontinuous packet timestamps.
    result = processes.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-af", f"asetpts=N/SR/TB,atrim=start={start}:end={end},asetpts=PTS-STARTPTS",
        "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-",
    ], capture_output=True, check=True, timeout=120)
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Expected readable finite audio for dialogue inspection")
    return samples


def _activity(samples):
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError as exc:
        raise RuntimeError("Dialogue inspection needs the local faster-whisper VAD runtime") from exc

    return get_speech_timestamps(samples, VadOptions(min_silence_duration_ms=250, speech_pad_ms=0))


def _levels(samples, origin):
    """Measure mono RMS and the start of the strongest 10 ms window in source seconds."""
    if not len(samples):
        return None
    power = np.square(samples, dtype=np.float64)
    if not power.any():
        return dict(rms_dbfs=None, peak_window_start=None)
    blocks = power[:len(power) // FRAME * FRAME]
    index = int(np.argmax(blocks.reshape(-1, FRAME).mean(axis=1))) if len(blocks) else 0
    return dict(rms_dbfs=round(float(10 * np.log10(power.mean())), 2),
                peak_window_start=round(origin + index * FRAME / RATE, 6))


def inspect_delivery(path: Path, analysis, selections, spans):
    """Measure short selections with one second of neighboring context where available.

    Returns:
        Evidence per selection in source seconds. Activity estimates never replace word times.
    """
    if not 1 <= len(spans) <= 4 or any(not 0 < s["duration"] <= 30 for s in spans):
        raise ValueError("inspect_audio requires 1–4 selections of up to 30 seconds each")
    reports = []
    if len(selections) != len(spans):
        raise ValueError("Each selection must have one source interval")
    for selection, span in zip(selections, spans):
        a, b = span["source_start"], span["source_end"]
        origin = max(0, a - 1)
        samples = _read(path, origin, min(analysis.duration, b + 1))
        stop = origin + len(samples) / RATE
        if stop < b - .001:
            raise ValueError("Audio ends before the selected dialogue interval")
        active = [(round(origin + t["start"] / RATE, 6), round(origin + t["end"] / RATE, 6))
                  for t in _activity(samples)]
        pauses = [(left[1], right[0]) for left, right in zip(active, active[1:])
                  if left[1] < b and right[0] > a]
        flags = []
        if not any(x < b and y > a for x, y in active):
            flags.append("no_speech_detected")
        for label, edge in (("start", a), ("end", b)):
            if any(x < edge < y for x, y in active):
                flags.append(f"{label}_inside_detected_speech")
        words = []
        if "segments" in selection:
            first, last = selection["segments"][0], selection["segments"][-1]
            for segment in range(first, last + 1):
                tokens = analysis.segments[segment].words
                lo, hi = selection.get("word_range", (0, len(tokens)))
                for index in range(lo, hi):
                    word = tokens[index]
                    x, y = max(a, word.start), min(b, word.end)
                    block = samples[round((x - origin) * RATE):round((y - origin) * RATE)] if y > x else []
                    words.append(dict(segment=segment, index=index, word=word.word, levels=_levels(block, x)))
        reports.append(dict(source_window=[origin, stop], speech_spans=active, gaps_between_speech=pauses,
                            warnings=flags, words=words, time_basis="source_seconds",
                            detector="silero_vad", min_silence_ms=250, speech_pad_ms=0))
    return reports
