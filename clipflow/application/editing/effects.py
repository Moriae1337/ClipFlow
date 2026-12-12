"""Mix each clip's own source sound effects under a rendered song."""
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from clipflow.contracts.plan import EditPlan
from clipflow.effects.bed import build_bed
from clipflow.effects.ports import EffectsSeparator
from clipflow.rendering.commands import end_fade

logger = logging.getLogger(__name__)

CONTEXT_SECONDS = 1.0  # separation context around each clip, as for voice lines


def source_spans(plan: EditPlan, context: float = CONTEXT_SECONDS) -> List[Tuple[str, float, float]]:
    """Merge the clips' source ranges, widened by ``context``, into spans to separate once each."""
    spans: Dict[str, List[List[float]]] = {}
    for clip in plan.clips:
        if getattr(clip, "time_map", None) is not None:
            continue
        start, end = max(0.0, clip.source_start - context), clip.source_end + context
        merged = spans.setdefault(clip.asset_path, [])
        merged.append([start, end])
    out = []
    for path, ranges in spans.items():
        ranges.sort()
        joined = [ranges[0]]
        for start, end in ranges[1:]:
            if start <= joined[-1][1]:
                joined[-1][1] = max(joined[-1][1], end)
            else:
                joined.append([start, end])
        out += [(path, start, end) for start, end in joined]
    return out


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
    spans = [(path, start, _read_audio(path, sr, start, end - start)) for path, start, end in source_spans(plan)]
    if not spans:
        return None
    # Live 000d: 53 spans separated one by one took 345 s, mostly chunk padding; one joined pass
    # costs about the audio itself. Silence between spans keeps one span's sound out of the next.
    gap = np.zeros((sr // 2, 2), dtype=np.float32)
    joined = np.concatenate([part for _, _, audio in spans for part in (audio, gap)]) if spans else gap
    effects = separator.effects(joined) if len(joined) else joined
    separated, at = [], 0
    for path, start, audio in spans:
        separated.append((path, start, effects[at : at + len(audio)]))
        at += len(audio) + len(gap)
    pieces, starts = [], []
    for clip in plan.clips:
        span = next(((s, fx) for p, s, fx in separated if p == clip.asset_path and s <= clip.source_start
                     and s + len(fx) / sr >= clip.source_start), None)
        piece = None
        if span is not None and getattr(clip, "time_map", None) is None:
            offset = int(round((clip.source_start - span[0]) * sr))
            # The timeline length wins: a clip never plays sound past its own picture.
            length = int(round(min(clip.source_end - clip.source_start, clip.timeline_end - clip.timeline_start) * sr))
            piece = span[1][offset : offset + length].copy()
            piece = piece if len(piece) else None
        pieces.append(piece)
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
