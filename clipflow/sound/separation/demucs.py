"""Demucs separation of voices from short excerpts."""

import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

from clipflow.core.hardware import MODEL_BUILD
from clipflow.core.onnx_runtime import OnnxModel, prefer_pytorch
from clipflow.core.paths import model_directory
from clipflow.sound.audio import AUDIO_SAMPLE_RATE, inverse_stft, stft

DEFAULT_SEPARATOR_MODEL = "htdemucs"

_HTD_NFFT = 4096
_HTD_HOP = 1024
_HTD_SEG_SECONDS = 7.8
_HTD_SEG_SAMPLES = int(_HTD_SEG_SECONDS * AUDIO_SAMPLE_RATE)
_HTD_SOURCES = ("drums", "bass", "other", "vocals")
_HTD_VOCALS_IDX = _HTD_SOURCES.index("vocals")


def _htd_spec_numpy(mix: np.ndarray) -> np.ndarray:
    """Compute complex centered STFT matching ``HTDemucs._spec`` (padded reflect + normalized)."""
    n_fft, hop = _HTD_NFFT, _HTD_HOP
    frame_count = int(np.ceil(mix.shape[-1] / hop))
    pad = hop // 2 * 3
    pad_right = pad + frame_count * hop - mix.shape[-1]
    padded = np.pad(mix, ((0, 0), (pad, pad_right)), mode="reflect")
    spec = stft(padded, n_fft, hop, pad_mode="reflect", normalization="frame")
    # Crop Demucs's exact outer frames and Nyquist bin to match HTDemucs._spec.
    return spec[:, :-1, 2 : 2 + frame_count].astype(np.complex64)


def _htd_ispec_numpy(spec: np.ndarray, length: int) -> np.ndarray:
    """Invert ``_htd_spec_numpy`` matching ``HTDemucs._ispec``."""
    n_fft, hop = _HTD_NFFT, _HTD_HOP
    # Restore Nyquist bin (zeros) and the 2 outer padding frames on each side.
    pad_spec = np.pad(spec, ((0, 0), (0, 0), (0, 1), (2, 2)), mode="constant")
    stems, ch, freq, n_frames = pad_spec.shape
    flat = pad_spec.reshape(stems * ch, freq, n_frames)
    out = inverse_stft(flat, n_fft, hop, length, normalization="frame", left_pad=hop // 2 * 3)
    return out.reshape(stems, ch, length)


def onnx_file() -> Path:
    """Return where the exported HTDemucs model belongs."""
    return model_directory(os.environ.get("CLIPFLOW_DEMUCS_DIR") or None, Path(".clipflow-models/dialogue")) / "htdemucs.onnx"


def _runs_on_onnx() -> bool:
    if not onnx_file().is_file():
        return False
    from huggingface_hub import try_to_load_from_cache

    weights = try_to_load_from_cache("adefossez/HTDemucs", "955717e8.safetensors")
    return not (isinstance(weights, str) and prefer_pytorch(Path(weights)))


class DemucsDialogueSeparator:
    """Load the separation model on first use."""

    def __init__(self) -> None:
        self._vocal_separator: Optional[tuple[str, Any]] = None  # The device and the model loaded on it.
        self._onnx: Any = None

    def _vocals_onnx(self, audio: np.ndarray, path: Path) -> np.ndarray:
        """Repeat `demucs.apply.apply_model` with 25% overlap: chunks take real neighbors as padding."""
        if self._onnx is None:
            self._onnx = OnnxModel(path)
        mix = audio.T.astype(np.float32)
        length, size = mix.shape[-1], _HTD_SEG_SAMPLES
        mono = mix.mean(axis=0)
        mean, deviation = float(mono.mean()), float(mono.std(ddof=1)) + 1e-8
        mix = (mix - mean) / deviation
        rise = np.arange(1, size // 2 + 1, dtype=np.float32)
        window = np.concatenate([rise, np.arange(size - size // 2, 0, -1, dtype=np.float32)]) / (size - size // 2)
        total, weights = np.zeros_like(mix), np.zeros(length, np.float32)
        for start in range(0, length, int(0.75 * size)):
            count = min(size, length - start)
            before = (size - count) // 2
            first = start - before
            known = mix[:, max(first, 0) : first + size]
            left = max(-first, 0)
            chunk = np.pad(known, ((0, 0), (left, size - left - known.shape[1])))
            total[:, start : start + count] += self._chunk(chunk)[:, before : before + count] * window[:count]
            weights[start : start + count] += window[:count]
        return (total / weights * deviation + mean).T

    def _chunk(self, chunk: np.ndarray) -> np.ndarray:
        spectrum = _htd_spec_numpy(chunk)
        bins, frames = spectrum.shape[-2:]
        # Real and imaginary parts are separate channels.
        parts = np.stack([spectrum.real, spectrum.imag], axis=1).reshape(1, 4, bins, frames).astype(np.float32)
        wave, masked = self._onnx.run({"mix": chunk[None], "mag": parts})
        voice = masked[0, _HTD_VOCALS_IDX].reshape(2, 2, bins, frames)
        return wave[0, _HTD_VOCALS_IDX] + _htd_ispec_numpy((voice[:, 0] + 1j * voice[:, 1])[None], chunk.shape[1])[0]

    def vocals(self, audio: np.ndarray) -> np.ndarray:
        """Return the voice of stereo 44.1 kHz samples shaped (frames, 2), leaving the input unchanged.

        Raises:
            RuntimeError: Neither the exported model nor the Demucs package is installed.
        """
        if _runs_on_onnx():
            return self._vocals_onnx(audio, onnx_file())
        try:
            import torch
            import yaml
            from demucs.api import Separator
            from demucs.hf import DEFAULT_NAMESPACE, BagOfModels, hf_repo_name, load_safetensors_model
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise RuntimeError(
                "Vocal separation needs Demucs. Download it in the Live player's Settings."
            ) from error

        # Separator's default loader can contact two remote repositories on a cache miss.
        class CachedSeparator(Separator):
            def _load_model(self):
                name = DEFAULT_SEPARATOR_MODEL
                repo = f"{DEFAULT_NAMESPACE}/{hf_repo_name(name)}"

                def cached(filename):
                    return hf_hub_download(repo, filename, local_files_only=True)

                with open(cached(f"{name}.yaml"), encoding="utf-8") as stream:
                    bag = yaml.safe_load(stream)
                models = [load_safetensors_model(cached(f"{sig}.safetensors")) for sig in bag["models"]]
                self._model = BagOfModels(models, bag.get("weights"), bag.get("segment")).eval()
                self._audio_channels = self._model.audio_channels
                self._samplerate = self._model.samplerate

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._vocal_separator is None or self._vocal_separator[0] != device:
            with MODEL_BUILD:
                self._vocal_separator = (device, CachedSeparator(model=DEFAULT_SEPARATOR_MODEL, device=device, shifts=0))
        separator = self._vocal_separator[1]
        if separator.samplerate != AUDIO_SAMPLE_RATE:
            raise ValueError("Expected a 44.1 kHz Demucs model.")
        waveform = torch.from_numpy(audio.T.copy())
        _, stems = separator.separate_tensor(waveform, sr=AUDIO_SAMPLE_RATE)
        return stems["vocals"].detach().cpu().numpy().T
