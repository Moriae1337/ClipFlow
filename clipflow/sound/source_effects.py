"""Separate each clip's own source effects and mix them under a rendered song."""

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Protocol

import numpy as np
from scipy.ndimage import minimum_filter1d

from clipflow.core import processes
from clipflow.core.contracts.plan import EditPlan


class EffectsSeparator(Protocol):
    """Pull the effects layer (no speech, no music) out of source audio."""

    sample_rate: int

    def effects(self, audio: np.ndarray) -> np.ndarray:
        """Return the effects of stereo `(samples, 2)` audio at `sample_rate`, same shape."""
        ...


QUIET_PEAK_DB = -35.0  # a clip whose loud effects frames stay under this is skipped
TARGET_PEAK_DB = -20.0  # the median kept clip's effects peak after the one shared gain
BELOW_SONG_DB = 4.0  # effects never come closer than this to the song at any moment


def effects_peak_db(piece: np.ndarray) -> float:
    """95th-percentile frame level of a mono or stereo piece, in dBFS."""
    hop = 1024
    mono = piece.mean(axis=1) if piece.ndim == 2 else piece
    if len(mono) < hop * 4:
        return -120.0
    frames = np.sqrt(np.mean(mono[: len(mono) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    return float(np.percentile(20 * np.log10(frames + 1e-9), 95))


def _level(audio: np.ndarray, window: int) -> np.ndarray:
    return np.sqrt(np.convolve((audio**2).mean(axis=1), np.ones(window) / window, mode="same")) + 1e-9


def build_bed(song: np.ndarray, pieces: List[Optional[np.ndarray]], starts: List[float], sr: int) -> np.ndarray:
    """Return a stereo bed the length of `song`: kept pieces at one gain, capped under the song.

    Args:
        song: Rendered song audio, `(samples, 2)`.
        pieces: Per clip, its stereo effects audio or None; quiet pieces are skipped.
        starts: Per clip, its start on the song's timeline in seconds.
    """
    kept = [(piece, effects_peak_db(piece), start) for piece, start in zip(pieces, starts) if piece is not None]
    kept = [row for row in kept if row[1] >= QUIET_PEAK_DB]
    bed = np.zeros_like(song)
    if not kept:
        return bed
    # One gain for every clip keeps a punch louder than footsteps, as in the source.
    gain = 10 ** ((TARGET_PEAK_DB - float(np.median([peak for _, peak, _ in kept]))) / 20)
    for original, _, start in kept:
        piece = original * gain
        fade = min(int(0.015 * sr), len(piece) // 4)
        if fade:
            ramp = np.linspace(0, 1, fade)[:, None]
            piece[:fade] *= ramp
            piece[len(piece) - fade :] *= ramp[::-1]
        t = max(0, round(start * sr))
        end = min(len(bed), t + len(piece))
        if end > t:
            bed[t:end] += piece[: end - t]
    # Louder beds bury the song, and on a loud song effects 14 dB under it are barely heard; this level was
    # chosen by ear between the two. The music still leads.
    window = max(1, int(0.2 * sr))
    cap = np.minimum(1.0, _level(song, window) * 10 ** (-BELOW_SONG_DB / 20) / _level(bed, window))
    # Smooth only after a wide minimum: at a sudden music drop the loud side's cap must not leak over.
    cap = minimum_filter1d(cap, size=2 * window + 1, mode="nearest")
    return bed * np.convolve(cap, np.ones(window) / window, mode="same")[:, None]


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


def source_windows(plan: EditPlan) -> list[SourceWindow]:
    """Group overlapping audio reads without losing repeated shots or their edit order."""
    ranges: Dict[str, list[tuple[float, float, int]]] = {}
    for index, clip in enumerate(plan.clips):
        if _scene_rate(clip) is None:
            continue
        ranges.setdefault(clip.asset_path, []).append((
            max(0.0, clip.source_start - CONTEXT_SECONDS), clip.source_end + CONTEXT_SECONDS, index,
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


def read_audio(path: str, sr: int, start: Optional[float] = None, duration: Optional[float] = None) -> np.ndarray:
    """Decode stereo float audio with FFmpeg; empty when the range has no audio."""
    import soundfile as sf

    with tempfile.TemporaryDirectory(prefix="clipflow_fx_") as folder:
        wav = Path(folder) / "audio.wav"
        seek = ["-ss", f"{start:.3f}"] if start is not None else []
        length = ["-t", f"{duration:.3f}"] if duration is not None else []
        processes.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *seek, "-i", path, *length, "-map", "0:a:0",
                        "-vn", "-ac", "2", "-ar", str(sr), str(wav)],
                       check=True, capture_output=True, stdin=subprocess.DEVNULL)
        audio, _ = sf.read(wav, dtype="float32", always_2d=True)
    return audio


def add_source_effects(plan: EditPlan, song_path: Path, work_dir: Path,
                       separator: EffectsSeparator) -> Optional[Path]:
    """Mix each clip's separated source effects under a rendered song, replacing its audio in place.

    Args:
        plan: The joined plan `song_path` was rendered from; its clips give the source ranges.

    Returns:
        The bed wav (`work_dir/song.effects.wav`), or None when no clip had effects.

    Raises:
        RuntimeError: Separation fails; the caller keeps the music-only song.
        subprocess.CalledProcessError: FFmpeg fails; `song_path` is left unchanged.
    """
    import soundfile as sf

    sr = separator.sample_rate
    spans = [(w, read_audio(w.path, sr, w.start, w.end - w.start)) for w in source_windows(plan)]
    if not spans:
        return None
    # 53 spans separated one by one took 345 s, mostly chunk padding; one joined pass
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
    song = read_audio(str(song_path), sr)
    bed = build_bed(song, pieces, starts, sr)
    if not bed.any():
        logger.info("No clip has source effects to mix")
        return None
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
        processes.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(song_path), "-i", str(mix_path),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(temporary)],
                       check=True, capture_output=True, stdin=subprocess.DEVNULL)
        os.replace(temporary, song_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    logger.info("Mixed source effects from %d of %d clips", sum(p is not None for p in pieces), len(plan.clips))
    return bed_path
