"""Read existing mixes and encoded exports without producing new workspace files."""

import io
import math

from clipflow.core.contracts.media import EXCERPT_SECONDS, MAX_MEASURE_MARKS, MEASURE_SECONDS
from clipflow.core.workspace import Workspace
from clipflow.sound.mix.accents import RATE
from clipflow.sound.mix.mix_measure import compare_windows, decode_window, levels, quiet_intervals
from clipflow.sound.mix.mix_render import measure_mix
from clipflow.sound.sound_timeline import audio_media

_QUIET_DBFS = -70.0


def sample_bounds(start, end, maximum):
    if not (math.isfinite(end) and 0 <= start < end and end - start <= maximum):
        raise ValueError(f"Choose a positive audio window of at most {maximum} seconds.")
    first, stop = round(start * RATE), round(end * RATE)
    if first >= stop:
        raise ValueError("Window is shorter than a sample.")
    return first, stop


def listen_audio(workspace: Workspace, path: str, start: float, end: float) -> bytes:
    """Return a short stereo PCM16 WAV on the file clock without normalization."""
    import soundfile as sf

    first, stop = sample_bounds(start, end, EXCERPT_SECONDS)
    pcm, _ = decode_window(audio_media(workspace, path, sfx=True), first, stop)
    with io.BytesIO() as buffer:
        sf.write(buffer, pcm, RATE, format="WAV", subtype="PCM_16")
        return buffer.getvalue()


def _report(path, first, stop, threshold, full=None):
    pcm, info = decode_window(path, first, stop, allow_missing=True)
    padding = info["leading_padding_samples"]
    intervals = quiet_intervals(pcm[padding:], first + padding, threshold)
    if full is None:
        full = measure_mix(path)
    return pcm, dict(stream=info, full_file=full, unavailable=[k for k, v in full.items() if v is None],
                     window=levels(pcm, first), actual_end_s=(first + len(pcm)) / RATE if len(pcm) else None,
                     quiet_intervals_s=intervals[:100], more_intervals=len(intervals) > 100)


def _mark(pcm, padding, first, left, right, threshold):
    part = pcm[left - first:right - first]
    values = levels(part, left)
    flags = []
    if len(part) < right - left:
        flags.append("incomplete")
    if left < first + padding:
        flags.append("before_stream")
    if len(part) and (values["rms_dbfs"] is None or values["rms_dbfs"] <= threshold):
        flags.append("quiet")
    return dict(**values, flags=flags)


def _window_report(source, path, first, stop, quiet_dbfs, full=None):
    pcm, target = _report(source, first, stop, quiet_dbfs, full)
    return pcm, dict(path=path, start_s=first / RATE, requested_end_s=stop / RATE, analysis_rate=RATE,
                     quiet_dbfs=quiet_dbfs, target=target, marks=[], listening="not_verified")


def inspect_audio_ranges(workspace: Workspace, path: str, ranges: list[list[float]]) -> list[dict]:
    """Measure up to three file-relative windows using one full-file loudness pass."""
    from clipflow.source.catalog.catalog_cache import source_signature

    if not 1 <= len(ranges) <= 3 or any(len(pair) != 2 for pair in ranges):
        raise ValueError("Use one to three [start, end] pairs")
    windows = [sample_bounds(start, end, MEASURE_SECONDS) for start, end in ranges]
    source = audio_media(workspace, path)
    signature = source_signature(source)
    reports, full = [], None
    for first, stop in windows:
        _, report = _window_report(source, path, first, stop, _QUIET_DBFS, full)
        full = report["target"]["full_file"]
        reports.append(report)
    if source_signature(source) != signature:
        raise ValueError("Audio changed during measurement")
    return reports


def inspect_audio(workspace: Workspace, path: str, start: float, end: float, reference=None,
                  marks=None, quiet_dbfs=_QUIET_DBFS) -> dict:
    """Measure a file and optionally compare the same file-relative interval in a reference."""
    first, stop = sample_bounds(start, end, MEASURE_SECONDS)
    if not -120 <= quiet_dbfs <= 0:
        raise ValueError("Use a quiet threshold between -120 and 0 dBFS.")
    if marks is not None and len(marks) > MAX_MEASURE_MARKS:
        raise ValueError(f"Use at most {MAX_MEASURE_MARKS} marks.")
    ranges = []
    for mark in marks or []:
        a, b = mark.get("preview_start"), mark.get("preview_end")
        if not all(type(v) in (int, float) and start <= v <= end for v in (a, b)):
            raise ValueError("Each mark needs preview_start and preview_end within the file window.")
        ranges.append(sample_bounds(a, b, MEASURE_SECONDS))
    source = audio_media(workspace, path)
    other = audio_media(workspace, reference) if reference is not None else None
    pcm, result = _window_report(source, path, first, stop, quiet_dbfs)
    target = result["target"]
    if other is not None:
        ref, baseline = _report(other, first, stop, quiet_dbfs)
        result.update(reference=dict(path=reference, **baseline), comparison=compare_windows(pcm, ref))
    for index, (left, right) in enumerate(ranges):
        observed = _mark(pcm, target["stream"]["leading_padding_samples"], first, left, right, quiet_dbfs)
        row = dict(index=index, start_s=left / RATE, end_s=right / RATE, target=observed)
        if other is not None:
            expected = _mark(ref, baseline["stream"]["leading_padding_samples"], first, left, right, quiet_dbfs)
            row["reference"] = expected
            if not expected["flags"] and observed["flags"]:
                observed["flags"].append("possible_loss")
            if expected["rms_dbfs"] is not None and observed["rms_dbfs"] is not None:
                row["rms_delta_db"] = observed["rms_dbfs"] - expected["rms_dbfs"]
                if row["rms_delta_db"] <= -12:
                    observed["flags"].append("level_drop")
        result["marks"].append(row)
    return result
