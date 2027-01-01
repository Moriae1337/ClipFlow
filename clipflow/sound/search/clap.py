"""Compare sounds with descriptions: prepare CLAP windows, run the model and pack its vectors."""

import json
import os
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from threading import Lock, Timer, current_thread
from typing import Any

import numpy as np

from clipflow.core.files import digest_json, direct, source_signature
from clipflow.core.hardware import MODEL_BUILD
from clipflow.core.onnx_runtime import OnnxModel, prefer_pytorch
from clipflow.core.paths import model_directory as resolve_model_directory
from clipflow.core.workspace import Workspace
from clipflow.sound.audio import RATE, decode_excerpt

SHORT = 10 * RATE
WIDTH = 2 * RATE
HOP = RATE
BLOCK = 60 * RATE
BATCH = 4
POLICY = ("timed-v2", RATE, SHORT, WIDTH, HOP, "repeatpad", "energy50ms")
FILES = "clap_text.onnx", "clap_audio.onnx"
_TOKENS = 75
_WINDOW, _HOP = 1024, 480  # Samples at 48 kHz.
_BANDS, _LOWEST, _HIGHEST = 64, 50, 14000
_LOCK = Lock()
_expiry: Timer | None = None


class SilentRecording(ValueError):
    """The complete decoded mono recording is silent."""


@dataclass(frozen=True)
class Windows:
    """Parallel arrays of unit vectors and source sample spans (start, end, local peak)."""

    vectors: np.ndarray
    spans: np.ndarray


def _dtype(dim: int) -> np.dtype:
    """Return the stored layout of one window: its span, then its vector."""
    return np.dtype([("span", "<i8", (3,)), ("vector", "<f4", (dim,))])


def pack(windows: Windows, dim: int) -> bytes:
    """Store the windows of one file as little-endian rows.

    Raises:
        ValueError: The vectors and spans do not match.
    """
    if windows.vectors.shape != (len(windows.spans), dim) or windows.spans.shape != (len(windows.vectors), 3):
        raise ValueError("Invalid CLAP window shapes.")
    data = np.empty(len(windows.vectors), dtype=_dtype(dim))
    data["span"] = windows.spans
    data["vector"] = windows.vectors
    return data.tobytes()


def unpack(data: bytes, dim: int) -> Windows:
    """Read what `pack` stored.

    Raises:
        ValueError: The data is missing, damaged or has impossible times.
    """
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


def _frames(path: Path) -> Iterator[tuple[int, np.ndarray]]:
    """Decode once for ordinary files and bound RAM for extended field recordings.

    Yields:
        The first sample of a window and its mono samples. A file of up to 10 seconds is one window.
    """
    offset = 0
    previous = -1
    while True:
        # Look ahead one sample to distinguish EOF from a full block. Keep enough
        # overlap for a final end-aligned window even when the tail is under one hop.
        size = BLOCK + WIDTH
        pcm = decode_excerpt(path, offset / RATE, (size + 1) / RATE).mean(axis=1)
        end = offset + len(pcm)
        if not offset and end <= SHORT:
            yield 0, pcm
            return
        final = len(pcm) <= size
        stop = end - WIDTH + 1 if final else offset + BLOCK
        for start in range(offset, stop, HOP):
            yield start, pcm[start - offset : start - offset + WIDTH]
            previous = start
        if final:
            if end - WIDTH > previous:
                yield end - WIDTH, pcm[-WIDTH:]
            return
        offset += BLOCK


def analyse(path: Path, encode: Callable[[list[np.ndarray]], np.ndarray]) -> Windows:
    """Return the vectors and source times of all windows that are not silent.

    Raises:
        SilentRecording: Every window is silent.
        ValueError: The file cannot be decoded or `encode` returned invalid vectors.
    """
    spans = []
    pending: list[np.ndarray] = []
    vectors: list[np.ndarray] = []
    frame = RATE // 20

    def flush() -> None:
        batch = np.asarray(encode(pending), dtype=np.float32)
        if batch.ndim != 2 or len(batch) != len(pending) or not np.isfinite(batch).all():
            raise ValueError("Invalid batch of CLAP embeddings.")
        vectors.extend(batch)
        pending.clear()

    for start, pcm in _frames(path):
        if not np.any(pcm):
            continue
        power = np.add.reduceat(pcm**2, np.arange(0, len(pcm), frame))
        power[-1] *= frame / (len(pcm) % frame or frame)
        left = int(power.argmax()) * frame
        peak = left + min(frame, len(pcm) - left) // 2
        spans.append((start, start + len(pcm), start + peak))
        pending.append(pcm)
        if len(pending) == BATCH:
            flush()
    if pending:
        flush()
    if not vectors:
        raise SilentRecording("No non-silent audio windows.")
    return Windows(np.stack(vectors), np.asarray(spans, dtype=np.int64))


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

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        text, audio = (folder / name for name in FILES)
        # A search is one short query, answered sooner on the processor than after compiling for a card.
        self._text, self._audio = OnnxModel(text, device="cpu"), OnnxModel(audio)

    @cached_property
    def _tokenizer(self) -> Any:
        """Load the tokenizer with the fixed length the export expects."""
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>", length=_TOKENS)
        tokenizer.enable_truncation(max_length=_TOKENS)
        return tokenizer

    def text(self, query: str) -> np.ndarray:
        """Embed one description."""
        found = self._tokenizer.encode(query)
        return self._text.run({"input_ids": np.array([found.ids], np.int64),
                               "attention_mask": np.array([found.attention_mask], np.int64)})[0]

    def audio(self, sounds: list[np.ndarray]) -> np.ndarray:
        """Embed a batch of sounds one at a time in input order."""
        return np.concatenate([self._audio.run({"input_features": features(sound)})[0] for sound in sounds])


def _release_idle_model() -> None:
    """Drop text-search weights after the last query in a burst."""
    with _LOCK:
        if _expiry is current_thread():
            _model.cache_clear()
            _exported.cache_clear()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()


def _schedule_release() -> None:
    """Free the model 30 seconds after the latest query."""
    global _expiry
    if _expiry is not None:
        _expiry.cancel()
    _expiry = Timer(30, _release_idle_model)
    _expiry.daemon = True
    _expiry.start()


def model_directory(ws: Workspace) -> Path:
    """Return the CLAP folder from the settings or, by default, inside the workspace."""
    default = ws.root / ".clipflow-models" / "clap"
    folder = resolve_model_directory(os.environ.get("CLIPFLOW_CLAP_DIR") or None, default)
    if folder == default:
        return ws.contained(default)
    return direct(folder)


def _model_key(folder: Path) -> str:
    """Fingerprint the weights and settings that decide the vectors."""
    entries = sorted(folder.iterdir())
    if any(not p.resolve().is_relative_to(folder) for p in entries):
        raise ValueError("CLAP entries must stay inside the model directory.")
    files = [p for p in entries if p.suffix in {".json", ".bin", ".safetensors", ".txt"}]
    if not any(p.suffix in {".bin", ".safetensors"} for p in files):
        # Beside PyTorch weights an export gives the same vectors, so it keeps their key and cached embeddings.
        files += [p for p in entries if p.suffix == ".onnx"]
    if not any(p.suffix in {".bin", ".safetensors", ".onnx"} for p in files):
        raise ValueError("Missing weights in the configured CLAP directory.")
    return digest_json([source_signature(p.resolve(), p.name) for p in files])


@lru_cache(maxsize=1)
def _model(folder: Path, revision: str) -> tuple[Any, Any]:
    """Load the PyTorch processor and model. Reload when local snapshot metadata changes."""
    with MODEL_BUILD:
        import torch
        from transformers import ClapModel, ClapProcessor

        processor: Any = ClapProcessor.from_pretrained(str(folder), local_files_only=True)
        if processor.feature_extractor.sampling_rate != RATE:
            raise ValueError("Expected a 48 kHz CLAP processor.")
        model = ClapModel.from_pretrained(str(folder), local_files_only=True, weights_only=True)
    return processor, model.eval().to("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def _exported(folder: Path, revision: str) -> ClapOnnx | None:
    """Return the ONNX model of this folder, or `None` when a file is missing or PyTorch is faster."""
    if not all((folder / name).is_file() for name in FILES) or prefer_pytorch(folder / "pytorch_model.bin"):
        return None
    return ClapOnnx(folder)


def _unit(x: Any) -> np.ndarray:
    """Scale one embedding to length one.

    Raises:
        ValueError: The embedding is empty or damaged.
    """
    vector = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(norm) or not norm:
        raise ValueError("Expected a finite nonzero CLAP embedding.")
    return vector / norm


class ClapBackend:
    """Share one local model, releasing the inference lock between audio batches."""

    def __init__(self, ws: Workspace) -> None:
        self.ws = ws
        self.folder = model_directory(ws)
        if not self.folder.is_dir():
            raise ValueError(
                "CLAP is required for local SFX search. Check CLIPFLOW_CLAP_DIR or download CLAP "
                "in the Live player's Settings. "
                "Inspect local sound files directly without ranking."
            )
        self.revision = _model_key(self.folder)
        try:
            config = json.loads((self.folder / "config.json").read_bytes())
            self.dim = int(config.get("projection_dim", 512))
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            raise ValueError("Invalid CLAP configuration. Check CLAP in the Live player's Settings.") from exc
        if not 0 < self.dim <= 65536:
            raise ValueError("Invalid CLAP projection dimension.")

    def current(self) -> bool:
        """Return whether the configured model is still the one loaded here."""
        return model_directory(self.ws) == self.folder and _model_key(self.folder) == self.revision

    def _encode(self, *, audio: list[np.ndarray] | tuple = (), query: str | None = None) -> np.ndarray:
        """Return unit vectors of a query or, without one, of a batch of sounds.

        Raises:
            RuntimeError: CLAP cannot be loaded or has another size than its configuration says.
        """
        # The lock also covers the imports: loading Transformers from two threads at once fails.
        with _LOCK:
            exported = _exported(self.folder, self.revision)
            if exported is not None:
                if query is not None:
                    _schedule_release()
                output = exported.audio(list(audio)) if query is None else exported.text(query)
                if output.shape[-1] != self.dim:
                    raise RuntimeError("CLAP output dimension differs from the model configuration.")
                return np.stack([_unit(x) for x in output])
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("Download CLAP in the Live player's Settings, or install the clap extra.") from exc
            with torch.inference_mode():
                try:
                    processor, model = _model(self.folder, self.revision)
                except (ImportError, OSError, ValueError) as exc:
                    raise RuntimeError(
                        "Cannot load CLAP. Check the clap extra and CLAP in the Live player's Settings."
                    ) from exc
                if processor.feature_extractor.nb_max_samples != SHORT:
                    raise RuntimeError("Timed SFX search requires a 10-second CLAP processor.")
                if query is not None:
                    _schedule_release()
                    tokens = processor(
                        text=[query],
                        truncation=True,
                        max_length=model.config.text_config.max_position_embeddings - 2,
                        return_tensors="pt",
                    ).to(model.device)
                    output = model.get_text_features(**tokens)
                else:
                    inputs = processor(audio=list(audio), sampling_rate=RATE, return_tensors="pt").to(model.device)
                    output = model.get_audio_features(**inputs)
                output = getattr(output, "pooler_output", output)  # Transformers 5 wraps the vectors.
                if output.shape[-1] != self.dim:
                    raise RuntimeError("CLAP output dimension differs from the model configuration.")
                return np.stack([_unit(x) for x in output.cpu().numpy()])

    def text(self, query: str) -> np.ndarray:
        """Return the unit vector of a description."""
        return self._encode(query=query)[0]

    def audio(self, path: Path) -> Windows:
        """Return the vectors of one recording."""
        return analyse(path, lambda batch: self._encode(audio=batch))
