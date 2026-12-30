"""Read source dialogue and measure muted ranges."""

import functools
import subprocess
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from clipflow.core import processes

PathLike = Union[Path, str]

MUTED_WINDOW = 0.1
MUTED_SECONDS = 2.0
MUTED_DB = -70.0


def transcript_snapshot(database: Any, source_id: str) -> Tuple[Optional[str], Optional[Any]]:
    """Read the transcript and its identifier from the same revision."""
    from clipflow.source.dialogue.transcript_store import get_transcript, latest_transcript_id

    transcript_id = latest_transcript_id(database.connection, source_id)
    analysis = None if transcript_id is None else get_transcript(database.connection, transcript_id)
    return transcript_id, analysis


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
        from clipflow.source.inventory import probe_video

        try:
            meta = probe_video(Path(path))
        except (OSError, ValueError, subprocess.SubprocessError):
            return ()
        return () if meta["has_audio"] else ((0.0, meta["duration_seconds"]),)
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
    from clipflow.source.inventory import probe_video

    if not selections or not all(isinstance(row, dict) and "source" in row for row in selections):
        raise ValueError(f"{Path(video).name} has no transcript; use source bounds or request prepare_audio lines first")
    return SpeechAnalysis(file_path=str(video), duration=probe_video(Path(video))["duration_seconds"], segments=[])
