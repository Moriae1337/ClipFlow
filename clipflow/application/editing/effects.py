"""Mix each clip's own source sound effects under a rendered song."""
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from clipflow.contracts.plan import EditPlan
from clipflow.effects.bed import build_bed
from clipflow.effects.ports import EffectsSeparator
from clipflow.rendering.commands import end_fade

logger = logging.getLogger(__name__)

CONTEXT_SECONDS = 1.0  # separation context around each clip, as for voice lines


def _scene_rate(clip) -> Optional[float]:
    """Return a uniform source rate, excluding nonlinear and accelerated time maps."""
    curve = getattr(clip, "time_map", None)
    if curve is None:
        return getattr(clip, "speed", 1.0)
    rate = (clip.source_end - clip.source_start) / (clip.timeline_end - clip.timeline_start)
    if rate > 1 + 1e-8:
        return None
    for key in curve.keyframes:
        if abs(key.source - clip.source_start - key.at * rate) > 1e-7:
            return None
        for handle in (key.incoming, key.outgoing):
            if handle and abs(handle.speed - rate) > 1e-8:
                return None
    return min(rate, 1.0)


def _scene_piece(clip, span, sr: int) -> Optional[np.ndarray]:
    """Align separated effects to picture, lowering pitch during uniform slow motion."""
    rate = _scene_rate(clip)
    if span is None or rate is None:
        return None
    start, samples = span
    offset = round((clip.source_start - start) * sr)
    length = round((clip.timeline_end - clip.timeline_start) * sr)
    available = round((clip.source_end - clip.source_start) * sr)
    piece = samples[offset:offset + available]
    if not len(piece) or not length:
        return None
    if rate >= 1 - 1e-8:
        return piece[:length].copy()
    # Use only samples inside the cut, even when separation included extra context.
    positions = np.arange(min(length, int(np.ceil(len(piece) / rate)))) * rate
    source = np.arange(len(piece))
    return np.column_stack([
        np.interp(positions, source, channel) for channel in piece.T
    ]).astype(piece.dtype)


class SourceWindow(NamedTuple):
    """One source interval in seconds and its consuming clip indices."""

    path: str
    start: float
    end: float
    clips: tuple[int, ...]


def source_windows(plan: EditPlan, context: float = CONTEXT_SECONDS) -> list[SourceWindow]:
    """Group overlapping audio reads without losing repeated shots or their edit order."""
    ranges: Dict[str, list[tuple[float, float, int]]] = {}
    for index, clip in enumerate(plan.clips):
        if _scene_rate(clip) is None:
            continue
        ranges.setdefault(clip.asset_path, []).append((
            max(0.0, clip.source_start - context), clip.source_end + context, index,
        ))
    windows = []
    for path, spans in ranges.items():
        spans.sort()
        start, end, first = spans[0]
        indices = [first]
        for a, b, index in spans[1:]:
            if a > end:
                windows.append(SourceWindow(path, start, end, tuple(sorted(indices))))
                start, end, indices = a, b, [index]
            else:
                end = max(end, b)
                indices.append(index)
        windows.append(SourceWindow(path, start, end, tuple(sorted(indices))))
    return windows


def source_spans(plan: EditPlan, context: float = CONTEXT_SECONDS) -> List[Tuple[str, float, float]]:
    """Return source windows without their clip ownership for existing callers."""
    return [(w.path, w.start, w.end) for w in source_windows(plan, context)]


def _read_audio(path: str, sr: int, start: Optional[float] = None, duration: Optional[float] = None) -> np.ndarray:
    """Decode stereo float audio with FFmpeg; empty when the range has no audio."""
    import soundfile as sf

    with tempfile.TemporaryDirectory(prefix="clipflow_fx_") as folder:
        wav = Path(folder) / "audio.wav"
        seek = ["-ss", f"{start:.3f}"] if start is not None else []
        length = ["-t", f"{duration:.3f}"] if duration is not None else []
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *seek, "-i", path, *length, "-map", "0:a:0",
                        "-vn", "-ac", "2", "-ar", str(sr), str(wav)],
                       check=True, capture_output=True, stdin=subprocess.DEVNULL)
        audio, _ = sf.read(wav, dtype="float32", always_2d=True)
    return audio


def add_source_effects(plan: EditPlan, song_path: Path, work_dir: Path,
                       separator: EffectsSeparator) -> Optional[Path]:
    """Mix each clip's separated source effects under a rendered song, replacing its audio in place.

    :param plan: The joined plan ``song_path`` was rendered from; its clips give the source ranges.
    :returns: The bed wav (``work_dir/song.effects.wav``), or None when no clip had effects.
    :raises RuntimeError: Separation fails; the caller keeps the music-only song.
    :raises subprocess.CalledProcessError: FFmpeg fails; ``song_path`` is left unchanged.
    """
    import soundfile as sf

    sr = separator.sample_rate
    spans = [(w, _read_audio(w.path, sr, w.start, w.end - w.start)) for w in source_windows(plan)]
    if not spans:
        return None
    # Live 000d: 53 spans separated one by one took 345 s, mostly chunk padding; one joined pass
    # costs about the audio itself. Silence between spans keeps one span's sound out of the next.
    gap = np.zeros((sr // 2, 2), dtype=np.float32)
    joined = np.concatenate([part for _, audio in spans for part in (audio, gap)]) if spans else gap
    effects = separator.effects(joined) if len(joined) else joined
    separated, at = {}, 0
    for window, audio in spans:
        span = (window.start, effects[at:at + len(audio)])
        for index in window.clips:
            separated[index] = span
        at += len(audio) + len(gap)
    pieces, starts = [], []
    for index, clip in enumerate(plan.clips):
        pieces.append(_scene_piece(clip, separated.get(index), sr))
        starts.append(clip.timeline_start - plan.music_start)
    song = _read_audio(str(song_path), sr)
    bed = build_bed(song, pieces, starts, sr)
    if not bed.any():
        logger.info("No clip has source effects to mix")
        return None
    # The song fades out at its end; the source's hits and steps must not cut off on the last frame either.
    _, length = end_fade(len(song) / sr)
    n = min(len(bed), int(round(length * sr)))
    if n:
        bed[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None]
    work_dir.mkdir(parents=True, exist_ok=True)
    bed_path = work_dir / "song.effects.wav"
    sf.write(bed_path, bed, sr)
    mixed = song + bed
    peak = float(np.abs(mixed).max())
    if peak > 0.99:
        mixed *= 0.99 / peak
    mix_path = work_dir / "song.mix.wav"
    sf.write(mix_path, mixed, sr)
    temporary = song_path.with_name(".clipflow-effects-" + song_path.name)
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(song_path), "-i", str(mix_path),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(temporary)],
                       check=True, capture_output=True, stdin=subprocess.DEVNULL)
        os.replace(temporary, song_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    logger.info("Mixed source effects from %d of %d clips", sum(p is not None for p in pieces), len(plan.clips))
    return bed_path
