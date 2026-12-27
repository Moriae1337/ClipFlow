"""Prepare CLAP windows, encode recordings and queries, and pack vectors for publication."""

import subprocess
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from clipflow.core.onnx_runtime import OnnxModel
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


FILES = "clap_text.onnx", "clap_audio.onnx"
_TOKENS = 75
_WINDOW, _HOP = 1024, 480  # Samples at 48 kHz.
_BANDS, _LOWEST, _HIGHEST = 64, 50, 14000


@lru_cache(maxsize=1)
def _mel_filters() -> np.ndarray:
    """Return Slaney's area-normalized mel filters, `[frequency, band]`."""
    step = 200 / 3
    knee, growth = 1000 / step, np.log(6.4) / 27  # Linear below 1 kHz, logarithmic above.

    def mel(hertz):
        return hertz / step if hertz < 1000 else knee + np.log(hertz / 1000) / growth

    marks = np.linspace(mel(_LOWEST), mel(_HIGHEST), _BANDS + 2)
    edges = np.where(marks < knee, marks * step, 1000 * np.exp(growth * (marks - knee)))
    slopes = edges - np.linspace(0, RATE / 2, _WINDOW // 2 + 1)[:, None]
    widths = np.diff(edges)
    filters = np.minimum(-slopes[:, :-2] / widths[:-1], slopes[:, 2:] / widths[1:])
    return np.maximum(filters, 0) * 2 / (edges[2:] - edges[:-2])


def features(sound: np.ndarray) -> np.ndarray:
    """Return the log-mel picture `[1, 1, time, band]` of a mono 48 kHz sound of at most 10 seconds.

    A shorter sound is repeated while it fits whole and then padded with silence, as in training.
    """
    if not 0 < len(sound) <= SHORT:
        raise ValueError("CLAP takes between one sample and 10 seconds of audio.")
    sound = np.tile(np.asarray(sound, np.float64), SHORT // len(sound))
    sound = np.pad(np.pad(sound, (0, SHORT - len(sound))), _WINDOW // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(sound, _WINDOW)[::_HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(_WINDOW + 1)[:-1])) ** 2
    return (10 * np.log10(np.maximum(power @ _mel_filters(), 1e-10))).astype(np.float32)[None, None]


class ClapOnnx:
    """Open each half of the model only when a query or a sound needs it."""

    def __init__(self, folder: Path):
        self.folder = folder
        text, audio = (folder / name for name in FILES)
        # A search is one short query, answered sooner on the processor than after compiling for a card.
        self._text, self._audio = OnnxModel(text, device="cpu"), OnnxModel(audio)

    @cached_property
    def _tokenizer(self):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>", length=_TOKENS)
        tokenizer.enable_truncation(max_length=_TOKENS)
        return tokenizer

    def text(self, query: str) -> np.ndarray:
        found = self._tokenizer.encode(query)
        return self._text.run({"input_ids": np.array([found.ids], np.int64),
                               "attention_mask": np.array([found.attention_mask], np.int64)})[0]

    def audio(self, sounds) -> np.ndarray:
        """Embed one sound or a list of sounds; the graph takes them one by one."""
        sounds = [sounds] if isinstance(sounds, np.ndarray) and sounds.ndim == 1 else sounds
        return np.concatenate([self._audio.run({"input_features": features(sound)})[0] for sound in sounds])
