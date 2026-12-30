"""BandIt Plus (Divide and Remaster) effects separation on the local GPU or CPU."""
import logging
import os
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Optional

import numpy as np

from clipflow.core import stft
from clipflow.core.hardware import MODEL_BUILD, is_cuda_runtime_failure
from clipflow.core.onnx_runtime import OnnxModel, prefer_pytorch
from clipflow.core.paths import model_directory

logger = logging.getLogger(__name__)

WEIGHTS = "model_bandit_plus_dnr_sdr_11.47.chpt"
# config_dnr_bandit_bsrnn_multi_mus64.yaml from the same release, model section.
MODEL_CONFIG: dict[str, Any] = dict(
    in_channel=1, stems=["speech", "music", "effects"], band_specs="musical", n_bands=64, fs=44100,
    require_no_overlap=False, require_no_gap=True, normalize_channel_independently=False,
    treat_channel_as_feature=True, n_sqm_modules=8, emb_dim=128, rnn_dim=256, bidirectional=True,
    rnn_type="GRU", mlp_dim=512, hidden_activation="Tanh", hidden_activation_kwargs=None, complex_mask=True,
    n_fft=2048, win_length=2048, hop_length=512, window_fn="hann_window", wkwargs=None, power=None,
    center=True, normalized=True, pad_mode="constant", onesided=True,
)
CHUNK = 264600  # 6 s, the training chunk
OVERLAP = 4  # Fewer passes over each second audibly change quiet speech.
# Two chunks at once need about 1.6 GB of graphics memory in half precision, one needs 0.9 GB.
PAIR_MEMORY = 2_000_000_000


def _stft_numpy(wave: np.ndarray, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Use torchaudio window-energy normalization and zero padding."""
    spec = stft.transform(wave, n_fft, hop, pad_mode="constant", normalization="window")
    return spec.astype(np.complex64)


def _istft_numpy(spec: np.ndarray, length: int, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Invert the window-normalized BandIt transform."""
    return stft.inverse(spec, n_fft, hop, length, normalization="window")


def _half_precision(module) -> None:
    """Run the recurrent layers in float16 on CUDA. Their error stays about 44 dB below the separated sound."""
    import torch

    forward = module.forward

    def half(features):
        with torch.autocast("cuda", torch.float16):
            return forward(features).float()

    module.forward = half


class BanditEffectsSeparator:
    """Load BandIt Plus on first use and split audio into speech, music and effects."""

    def __init__(self, weights_dir: Optional[Path] = None) -> None:
        explicit = weights_dir or os.environ.get("CLIPFLOW_BANDIT_DIR") or None
        root = model_directory(str(explicit) if explicit else None, Path(".clipflow-models/bandit"))
        self.weights = root / WEIGHTS
        self._model: Any = None
        self._onnx: Any = None
        self._device = "cpu"
        self._force_cpu = False

    @property
    def onnx_file(self) -> Path:
        """The exported model, used unless PyTorch can run on CUDA."""
        return self.weights.with_suffix(".onnx")

    def _separate_onnx(self, audio: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
        if self._onnx is None:
            self._onnx = OnnxModel(self.onnx_file)
        mix = np.ascontiguousarray(audio.T, dtype=np.float32)
        step, fade = CHUNK // OVERLAP, CHUNK // 10
        window = np.ones(CHUNK, dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        window[:fade], window[-fade:] = ramp, ramp[::-1]
        border = CHUNK - step
        padded = np.pad(mix, ((0, 0), (border, border + CHUNK)), mode="constant")
        total = np.zeros((len(names), 2, padded.shape[-1]), dtype=np.float32)
        weight = np.zeros(padded.shape[-1], dtype=np.float32)
        starts = range(0, border + mix.shape[-1], step)
        for start in starts:
            chunk = padded[:, start : start + CHUNK]
            spec = _stft_numpy(chunk, MODEL_CONFIG["n_fft"], MODEL_CONFIG["hop_length"])
            x_ri = np.stack([spec.real, spec.imag], axis=1).astype(np.float32, copy=False)
            stems_ri = self._onnx.run({"x_ri": x_ri})[0]
            for stem_i in range(len(names)):
                s_spec = stems_ri[stem_i, :, 0] + 1j * stems_ri[stem_i, :, 1]
                wave = _istft_numpy(s_spec, CHUNK, MODEL_CONFIG["n_fft"], MODEL_CONFIG["hop_length"])
                total[stem_i, :, start : start + CHUNK] += wave * window
            weight[start : start + CHUNK] += window
        out = (total / np.maximum(weight, 1e-6))[:, :, border : border + mix.shape[-1]]
        return {name: data.T.copy() for name, data in zip(names, out)}

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.weights.is_file():
            raise RuntimeError(f"BandIt weights not found: {self.onnx_file} or {self.weights}")
        try:
            import torch

            from clipflow.sound.bandit_model.bsrnn.wrapper import (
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
        """Separate stereo 44.1 kHz input into co-timed speech, music and effects."""
        names = MODEL_CONFIG["stems"]
        if self.onnx_file.is_file() and (find_spec("librosa") is None or not prefer_pytorch(self.weights, recurrent=True)):
            return self._separate_onnx(audio, names)
        try:
            return self._separate_once(audio, names)
        except Exception as error:
            if self._device != "cuda" or not is_cuda_runtime_failure(error):
                raise
            reason = str(error)
        # Restart the whole excerpt to discard partially accumulated chunks.
        self._model = None
        self._device = "cpu"
        self._force_cpu = True
        logger.warning("BandIt CPU fallback: %s", reason)
        return self._separate_once(audio, names)

    def _chunks_at_once(self) -> int:
        """Pair chunks on CUDA while its free memory allows it."""
        if self._device != "cuda":
            return 1
        import torch

        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        return 2 if free >= PAIR_MEMORY else 1

    def _separate_once(self, audio: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
        import torch
        from torch.nn import functional as F

        model = self._load()
        mix = torch.from_numpy(np.ascontiguousarray(audio.T, dtype=np.float32))
        step, fade = CHUNK // OVERLAP, CHUNK // 10
        window = torch.ones(CHUNK)
        ramp = torch.linspace(0, 1, fade)
        window[:fade], window[-fade:] = ramp, ramp.flip(0)
        border = CHUNK - step
        # Pad so every real sample is covered by full-weight chunk middles.
        padded = F.pad(mix, (border, border + CHUNK))
        total = torch.zeros(len(names), 2, padded.shape[-1])
        weight = torch.zeros(padded.shape[-1])
        # Later chunks hold only padding and never reach the returned samples.
        starts = range(0, border + mix.shape[-1], step)
        size = self._chunks_at_once()
        with torch.no_grad():
            for first in range(0, len(starts), size):
                group = starts[first : first + size]
                parts = torch.stack([padded[:, start : start + CHUNK] for start in group]).to(self._device)
                for start, stems in zip(group, model(parts).float().cpu()):
                    total[:, :, start : start + CHUNK] += stems * window
                    weight[start : start + CHUNK] += window
        out = (total / weight.clamp_min(1e-6))[:, :, border : border + mix.shape[-1]]
        return {name: data.T.numpy() for name, data in zip(names, out)}
