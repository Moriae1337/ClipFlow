"""Read source dialogue and measure muted ranges."""

import functools
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import List, Tuple, Union

from clipflow.core import processes

PathLike = Union[Path, str]

MUTED_WINDOW = 0.1
MUTED_SECONDS = 2.0
MUTED_DB = -70.0


def _video_audio_bounds(path: Path) -> tuple[float, bool]:
    """Read source duration and audio presence, skipping attached cover images."""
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
        return duration, any(s["codec_type"] == "audio" for s in data["streams"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError, StopIteration) as error:
        raise ValueError("Missing or invalid video duration, FPS or dimensions") from error


@functools.lru_cache(maxsize=8)
def _muted_spans(path: str, stamp: Tuple[int, int]) -> Tuple[Tuple[float, float], ...]:
    import numpy as np

    rate = 8000
    run = processes.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path,
         "-map", "0:a:0", "-vn", "-ac", "1",
         "-ar", str(rate), "-f", "s16le", "-"],
        capture_output=True,
    )
    if run.returncode != 0:
        try:
            duration, has_audio = _video_audio_bounds(Path(path))
        except (OSError, ValueError, subprocess.SubprocessError):
            return ()
        return () if has_audio else ((0.0, duration),)
    samples = np.frombuffer(run.stdout, np.int16).astype(np.float32) / 32768
    step = int(rate * MUTED_WINDOW)
    if len(samples) < step:
        return ()  # Less than one window cannot establish sustained silence.
    windows = samples[: len(samples) // step * step].reshape(-1, step)
    quiet = 20 * np.log10(np.sqrt((windows ** 2).mean(axis=1)) + 1e-12) < MUTED_DB
    spans, begin = [], None
    for k, still in enumerate([*quiet, False]):
        if still and begin is None:
            begin = k
        elif not still and begin is not None:
            if (k - begin) * MUTED_WINDOW >= MUTED_SECONDS:
                spans.append((round(begin * MUTED_WINDOW, 2), round(k * MUTED_WINDOW, 2)))
            begin = None
    return tuple(spans)


def muted_spans(video: PathLike) -> List[Tuple[float, float]]:
    """Return source spans, at least 2 s long, where the video's sound is digital silence.

    One source went silent from 117 s to its end; its talking shots had no transcript there,
    passed every silent-mouth check and became an edit of mouths talking with no voice.

    Returns:
        Finite source intervals in seconds, the video duration for a missing audio track, or an empty list if
        no silence could be established.
    """
    try:
        stat = Path(video).stat()
    except OSError:
        return []
    return list(_muted_spans(str(Path(video).resolve()), (stat.st_mtime_ns, stat.st_size)))


def manual_audio(video, selections):
    """Provide source bounds without requiring transcript generation for manual excerpts."""
    from clipflow.core.contracts.sound.speech import SpeechAnalysis

    if not selections or not all(isinstance(row, dict) and "source" in row for row in selections):
        raise ValueError(f"{Path(video).name} has no transcript; use source bounds or request prepare_audio lines first")
    return SpeechAnalysis(file_path=str(video), duration=_video_audio_bounds(Path(video))[0], segments=[])
