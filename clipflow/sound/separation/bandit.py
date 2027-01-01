"""BandIt Plus (Divide and Remaster) effects separation on the local GPU or CPU."""

import logging
import os
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from clipflow.core.hardware import MODEL_BUILD, is_cuda_runtime_failure
from clipflow.core.onnx_runtime import OnnxModel, prefer_pytorch
from clipflow.core.paths import model_directory
from clipflow.sound.audio import AUDIO_SAMPLE_RATE, inverse_stft, stft

logger = logging.getLogger(__name__)

WEIGHTS = "model_bandit_plus_dnr_sdr_11.47.chpt"
# config_dnr_bandit_bsrnn_multi_mus64.yaml from the same release, model section.
MODEL_CONFIG: dict[str, Any] = dict(
    stems=["speech", "music", "effects"], n_bands=64, fs=AUDIO_SAMPLE_RATE,
    n_sqm_modules=8, emb_dim=128, rnn_dim=256, mlp_dim=512, n_fft=2048, hop_length=512,
)
CHUNK = 264600  # 6 s, the training chunk
OVERLAP = 4  # Fewer passes over each second audibly change quiet speech.
# Two chunks at once need about 1.6 GB of graphics memory in half precision, one needs 0.9 GB.
PAIR_MEMORY = 2_000_000_000


def _overlap_add(audio: np.ndarray, separate: Callable[[np.ndarray], np.ndarray], at_once: int = 1) -> dict[str, np.ndarray]:
    """Separate overlapping chunks and join them with short fades.

    Args:
        audio: Stereo samples, shaped (frames, 2).
        separate: Turns chunks (chunk, channel, sample) into stems (chunk, stem, channel, sample).
        at_once: Chunks given to `separate` together.
    """
    names = MODEL_CONFIG["stems"]
    mix = np.ascontiguousarray(audio.T, dtype=np.float32)
    step, fade = CHUNK // OVERLAP, CHUNK // 10
    window = np.ones(CHUNK, dtype=np.float32)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    window[:fade], window[-fade:] = ramp, ramp[::-1]
    # Pad so every real sample is covered by full-weight chunk middles.
    border = CHUNK - step
    padded = np.pad(mix, ((0, 0), (border, border + CHUNK)))
    total = np.zeros((len(names), *padded.shape), dtype=np.float32)
    weight = np.zeros(padded.shape[-1], dtype=np.float32)
    # Later chunks hold only padding and never reach the returned samples.
    starts = range(0, border + mix.shape[-1], step)
    for first in range(0, len(starts), at_once):
        group = starts[first : first + at_once]
        parts = np.stack([padded[:, start : start + CHUNK] for start in group])
        for start, stems in zip(group, separate(parts)):
            total[:, :, start : start + CHUNK] += stems * window
            weight[start : start + CHUNK] += window
    out = (total / np.maximum(weight, 1e-6))[:, :, border : border + mix.shape[-1]]
    return {name: data.T.copy() for name, data in zip(names, out)}


def _half_precision(module: Any) -> None:
    """Run the recurrent layers in float16 on CUDA. Their error stays about 44 dB below the separated sound."""
    import torch

    forward = module.forward

    def half(features):
        with torch.autocast("cuda", torch.float16):
            return forward(features).float()

    module.forward = half


class BanditEffectsSeparator:
    """Load BandIt Plus on first use and split audio into speech, music and effects."""

    def __init__(self) -> None:
        root = model_directory(os.environ.get("CLIPFLOW_BANDIT_DIR") or None, Path(".clipflow-models/bandit"))
        self.weights = root / WEIGHTS
        self._model: Any = None
        self._onnx: Any = None
        self._device = "cpu"
        self._force_cpu = False

    @property
    def onnx_file(self) -> Path:
        """Return the exported model, used unless PyTorch can run on CUDA."""
        return self.weights.with_suffix(".onnx")

    def _separate_onnx(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        if self._onnx is None:
            self._onnx = OnnxModel(self.onnx_file)
        size, hop = MODEL_CONFIG["n_fft"], MODEL_CONFIG["hop_length"]

        def separate(parts: np.ndarray) -> np.ndarray:
            spec = stft(parts[0], size, hop, pad_mode="constant", normalization="window").astype(np.complex64)
            stems = self._onnx.run({"x_ri": np.stack([spec.real, spec.imag], axis=1)})[0]
            return np.stack([[inverse_stft(stem[:, 0] + 1j * stem[:, 1], size, hop, CHUNK, normalization="window")
                              for stem in stems]])

        return _overlap_add(audio, separate)

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.weights.is_file():
            raise RuntimeError(f"BandIt weights not found: {self.onnx_file} or {self.weights}")
        try:
            import torch

            from clipflow.sound.separation.bandit_model import (
                MultiMaskMultiSourceBandSplitRNNSimple,
            )
        except ImportError as error:
            raise RuntimeError(
                "Source effects need BandIt. Download it in the Live player's Settings, or install clipflow[bandit]."
            ) from error
        with MODEL_BUILD:
            model = MultiMaskMultiSourceBandSplitRNNSimple(**MODEL_CONFIG)
        state = torch.load(self.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("state_dict", state))
        self._device = "cuda" if not self._force_cpu and torch.cuda.is_available() else "cpu"
        if self._device == "cuda":
            _half_precision(model.bsrnn.tf_model)
        self._model = model.to(self._device).eval()
        logger.info("Loaded BandIt Plus on %s", self._device.upper())
        return self._model

    def stems(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        """Split sound into speech, music and effects.

        Args:
            audio: Stereo 44.1 kHz samples, shaped (frames, 2).

        Returns:
            Samples of the same shape by stem name.

        Raises:
            RuntimeError: The model is missing or failed.
        """
        if self.onnx_file.is_file() and (find_spec("librosa") is None or not prefer_pytorch(self.weights, recurrent=True)):
            return self._separate_onnx(audio)
        try:
            return self._separate_pytorch(audio)
        except Exception as error:
            if self._device != "cuda" or not is_cuda_runtime_failure(error):
                raise
            reason = str(error)
        # Restart the whole excerpt to discard partially accumulated chunks.
        self._model = None
        self._device = "cpu"
        self._force_cpu = True
        logger.warning("BandIt CPU fallback: %s", reason)
        return self._separate_pytorch(audio)

    def _chunks_at_once(self) -> int:
        """Return how many chunks fit in the free graphics memory, one on the processor."""
        if self._device != "cuda":
            return 1
        import torch

        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        return 2 if free >= PAIR_MEMORY else 1

    def _separate_pytorch(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        import torch

        model = self._load()

        def separate(parts: np.ndarray) -> np.ndarray:
            return model(torch.from_numpy(parts).to(self._device)).float().cpu().numpy()

        with torch.no_grad():
            return _overlap_add(audio, separate, self._chunks_at_once())
