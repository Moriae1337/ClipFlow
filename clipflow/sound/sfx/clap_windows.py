"""Prepare timed CLAP windows and pack a complete recording for atomic publication."""

import subprocess
from dataclasses import dataclass

import numpy as np

from clipflow.sound.mix.accents import RATE, decode_excerpt

SHORT = 10 * RATE
WIDTH = 2 * RATE
HOP = RATE
BLOCK = 60 * RATE
BATCH = 4
POLICY = ("timed-v2", RATE, SHORT, WIDTH, HOP, "repeatpad", "energy50ms")


@dataclass(frozen=True)
class Windows:
    """Parallel arrays of unit vectors and source sample spans (start, end, local peak)."""

    vectors: np.ndarray
    spans: np.ndarray


def _dtype(dim):
    return np.dtype([("span", "<i8", (3,)), ("vector", "<f4", (dim,))])


def pack(windows, dim):
    """Store all rows of one file in a versioned scope using little-endian values."""
    if windows.vectors.shape != (len(windows.spans), dim) or windows.spans.shape != (len(windows.vectors), 3):
        raise ValueError("Invalid CLAP window shapes.")
    data = np.empty(len(windows.vectors), dtype=_dtype(dim))
    data["span"] = windows.spans
    data["vector"] = windows.vectors
    return data.tobytes()


def unpack(data, dim):
    """Reject damaged vectors and invalid source offsets before ranking."""
    if not isinstance(data, bytes) or not data:
        raise ValueError("Missing CLAP window data.")
    rows = np.frombuffer(data, dtype=_dtype(dim))
    spans = rows["span"]
    start, end, peak = spans.T
    vectors = rows["vector"]
    if (
        (start < 0).any()
        or (start > peak).any()
        or (peak >= end).any()
        or (end - start > SHORT).any()
        or (np.diff(start) <= 0).any()
        or not np.isfinite(vectors).all()
        or (np.abs((vectors * vectors).sum(axis=1) - 1) > 1e-3).any()
    ):
        raise ValueError("Invalid CLAP window data.")
    return Windows(vectors, spans)


def _wav_block(path, offset, count):
    """Decode a bounded WAV block in-process if the FFmpeg executable fails."""
    import av

    chunks = []
    remaining = count
    with av.open(str(path), format="wav") as source:
        stream = source.streams.audio[0]
        if offset:
            source.seek(round(offset / RATE / stream.time_base), stream=stream)
        resampler = av.AudioResampler(format="flt", layout="stereo", rate=RATE)
        for frame in source.decode(stream):
            for audio in resampler.resample(frame):
                chunk = audio.to_ndarray().reshape(-1, 2)[:remaining]
                chunks.append(chunk)
                remaining -= len(chunk)
            if not remaining:
                break
        if remaining:
            for audio in resampler.resample(None):
                chunks.append(audio.to_ndarray().reshape(-1, 2))
    if not chunks:
        raise ValueError("Empty WAV block.")
    pcm = np.concatenate(chunks)[:count]
    if not np.isfinite(pcm).all():
        raise ValueError("Invalid WAV samples.")
    return pcm


def _frames(path, check):
    """Decode once for ordinary files and bound RAM for extended field recordings."""
    offset = 0
    previous = -1
    while True:
        check()
        # Look ahead one sample to distinguish EOF from a full block. Keep enough
        # overlap for a final end-aligned window even when the tail is under one hop.
        size = BLOCK + WIDTH
        try:
            stereo = decode_excerpt(path, offset / RATE, (size + 1) / RATE)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            if path.suffix.lower() != ".wav":
                raise
            check()
            try:
                stereo = _wav_block(path, offset, size + 1)
            except (OSError, ValueError, IndexError) as fallback:
                raise exc from fallback
        pcm = stereo.mean(axis=1)
        end = offset + len(pcm)
        if not offset and end <= SHORT:
            yield 0, pcm, True
            return
        final = len(pcm) <= size
        stop = end - WIDTH + 1 if final else offset + BLOCK
        for start in range(offset, stop, HOP):
            yield start, pcm[start - offset : start - offset + WIDTH], False
            previous = start
        if final:
            if end - WIDTH > previous:
                yield end - WIDTH, pcm[-WIDTH:], False
            return
        offset += BLOCK


def analyse(path, encode, check, cached_short=None):
    """Encode non-silent windows and return their source times and cache reuse flag."""
    spans, pending, vectors = [], [], []
    hit = False
    frame = RATE // 20

    def flush():
        check()
        batch = np.asarray(encode(pending), dtype=np.float32)
        if batch.ndim != 2 or len(batch) != len(pending) or not np.isfinite(batch).all():
            raise ValueError("Invalid batch of CLAP embeddings.")
        vectors.extend(batch)
        pending.clear()

    for start, pcm, short in _frames(path, check):
        if not np.any(pcm):
            continue
        power = np.add.reduceat(pcm**2, np.arange(0, len(pcm), frame))
        power[-1] *= frame / (len(pcm) % frame or frame)
        left = int(power.argmax()) * frame
        peak = left + min(frame, len(pcm) - left) // 2
        spans.append((start, start + len(pcm), start + peak))
        if short and cached_short is not None:
            vector, hit = cached_short(pcm)
            vectors.append(vector)
        else:
            pending.append(pcm)
            if len(pending) == BATCH:
                flush()
    if pending:
        flush()
    if not vectors:
        raise SilentRecording("No non-silent audio windows.")
    return Windows(np.stack(vectors), np.asarray(spans, dtype=np.int64)), hit


class SilentRecording(ValueError):
    """The complete decoded mono recording is silent."""
