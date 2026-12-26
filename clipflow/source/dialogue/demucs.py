"""Demucs separation of selected short excerpts only."""

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from clipflow.core.contracts.sound.speech import (
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE,
    DEFAULT_SEPARATOR_MODEL,
    VOICE_CONTEXT_SECONDS,
    DialogueOption,
    IsolatedDialogue,
)
from clipflow.core.hardware import MODEL_BUILD, is_cuda_runtime_failure
from clipflow.core.onnx_runtime import OnnxModel, prefer_pytorch
from clipflow.core.paths import model_directory
from clipflow.core.processes import run_checked

logger = logging.getLogger(__name__)

_HTD_NFFT = 4096
_HTD_HOP = 1024
_HTD_SEG_SECONDS = 7.8
_HTD_SEG_SAMPLES = int(_HTD_SEG_SECONDS * AUDIO_SAMPLE_RATE)
_HTD_SOURCES = ("drums", "bass", "other", "vocals")
_HTD_VOCALS_IDX = _HTD_SOURCES.index("vocals")


def _htd_spec_numpy(mix: np.ndarray) -> np.ndarray:
    """Compute complex centered STFT matching ``HTDemucs._spec`` (padded reflect + normalized)."""
    n_fft, hop = _HTD_NFFT, _HTD_HOP
    le = int(np.ceil(mix.shape[-1] / hop))
    pad = hop // 2 * 3
    pad_right = pad + le * hop - mix.shape[-1]
    padded = np.pad(mix, ((0, 0), (pad, pad_right)), mode="reflect")
    # Center pad (n_fft // 2) matching torch.stft(center=True, pad_mode="reflect").
    padded = np.pad(padded, ((0, 0), (n_fft // 2, n_fft // 2)), mode="reflect")
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    stride_c, stride_t = padded.strides
    n_frames = 1 + (padded.shape[1] - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(padded.shape[0], n_frames, n_fft),
        strides=(stride_c, hop * stride_t, stride_t),
    )
    spec = np.fft.rfft(frames * window, axis=-1) / np.sqrt(float(n_fft))
    spec = np.transpose(spec, (0, 2, 1))
    # Crop Demucs's exact outer frames and Nyquist bin to match HTDemucs._spec.
    return spec[:, :-1, 2 : 2 + le].astype(np.complex64)


def _htd_ispec_numpy(spec: np.ndarray, length: int) -> np.ndarray:
    """Invert ``_htd_spec_numpy`` matching ``HTDemucs._ispec``."""
    n_fft, hop = _HTD_NFFT, _HTD_HOP
    # Restore Nyquist bin (zeros) and the 2 outer padding frames on each side.
    pad_spec = np.pad(spec, ((0, 0), (0, 0), (0, 1), (2, 2)), mode="constant")
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    win2 = window * window
    stems, ch, freq, n_frames = pad_spec.shape
    flat = pad_spec.reshape(stems * ch, freq, n_frames)
    frames = np.fft.irfft(np.transpose(flat, (0, 2, 1)) * np.sqrt(float(n_fft)), n=n_fft, axis=-1).astype(np.float32)
    frames *= window
    out_len = n_fft + (n_frames - 1) * hop
    out = np.zeros((flat.shape[0], out_len), dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    for t in range(n_frames):
        s = t * hop
        out[:, s : s + n_fft] += frames[:, t]
        wsum[s : s + n_fft] += win2
    trim = n_fft // 2 + hop // 2 * 3
    wsum = np.maximum(wsum[trim : trim + length], 1e-11)
    out = out[:, trim : trim + length] / wsum
    return out.reshape(stems, ch, length)


def onnx_file() -> Path:
    """Where the exported HTDemucs model belongs."""
    return model_directory(os.environ.get("CLIPFLOW_DEMUCS_DIR") or None, Path(".clipflow-models/dialogue")) / "htdemucs.onnx"


def _runs_on_onnx() -> bool:
    if not onnx_file().is_file():
        return False
    from huggingface_hub import try_to_load_from_cache

    weights = try_to_load_from_cache("adefossez/HTDemucs", "955717e8.safetensors")
    return not (isinstance(weights, str) and prefer_pytorch(Path(weights)))


def _context(option: DialogueOption) -> tuple[float, float]:
    """Return the start and duration in seconds of the phrase with the context around it."""
    start = max(0.0, option.source_start - VOICE_CONTEXT_SECONDS)
    return start, min(option.source_duration, option.source_end + VOICE_CONTEXT_SECONDS) - start


def _isolated(option: DialogueOption, context_start: float, stem_path: Path) -> IsolatedDialogue:
    return IsolatedDialogue(
        asset_path=str(stem_path.resolve()),
        source_start=option.source_start - context_start,
        source_end=option.source_end - context_start,
    )


class DemucsDialogueSeparator:
    """Load optional separation models only when selected excerpts need isolation."""

    def __init__(self, *, runner: Optional[Callable[[list[str]], None]] = None) -> None:
        self.runner = runner if runner is not None else run_checked
        self._device: Optional[str] = None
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
        """Separate decoded stereo 44.1 kHz frames without modifying the input."""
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

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self._vocal_separator is None or self._vocal_separator[0] != device:
            with MODEL_BUILD:
                self._vocal_separator = (device, CachedSeparator(model=DEFAULT_SEPARATOR_MODEL, device=device, shifts=0))
        separator = self._vocal_separator[1]
        if separator.samplerate != AUDIO_SAMPLE_RATE:
            raise ValueError("Expected a 44.1 kHz Demucs model.")
        waveform = torch.from_numpy(audio.T.copy())
        _, stems = separator.separate_tensor(waveform, sr=AUDIO_SAMPLE_RATE)
        return stems["vocals"].detach().cpu().numpy().T

    def _fallback_to_cpu(self, reason: str) -> Any:
        """Keep subsequent excerpts on CPU after a recognized CUDA failure."""
        from demucs.api import Separator

        self._device = "cpu"
        logger.warning("Demucs CPU fallback: %s", reason)
        with MODEL_BUILD:
            return Separator(model=DEFAULT_SEPARATOR_MODEL, device="cpu")

    def _separate_phrase(
        self, separator: Any, crop_path: Path, option: DialogueOption, crop_duration: float
    ) -> dict[str, Any]:
        """Record one inference attempt without changing the excerpt's source coordinates."""
        logger.info("Isolating voice for %s (%.2fs including context)", option.cue_id, crop_duration)
        _, separated = separator.separate_audio_file(str(crop_path))
        return separated

    def _crop(self, option: DialogueOption, context_start: float, crop_duration: float, crop_path: Path) -> None:
        """Extract the phrase with its context as stereo 44.1 kHz audio."""
        self.runner(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-ss",
                f"{context_start:.3f}",
                "-i",
                option.source_video_path,
                "-t",
                f"{crop_duration:.3f}",
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                str(AUDIO_CHANNELS),
                "-ar",
                str(AUDIO_SAMPLE_RATE),
                str(crop_path),
            ]
        )

    def _isolate_onnx(self, selected: List[DialogueOption], output_dir: Path) -> Dict[str, IsolatedDialogue]:
        import soundfile

        results: Dict[str, IsolatedDialogue] = {}
        for option in selected:
            context_start, crop_duration = _context(option)
            with tempfile.TemporaryDirectory(prefix="clipflow_voice_") as temp_name:
                crop_path = Path(temp_name) / f"{option.cue_id}.wav"
                self._crop(option, context_start, crop_duration, crop_path)
                try:
                    audio, _ = soundfile.read(crop_path, dtype="float32", always_2d=True)
                    voice = self.vocals(audio)
                except Exception as error:
                    logger.warning("Could not isolate selected phrase %s: %s", option.cue_id, error)
                    continue
            stem_path = output_dir / f"{option.cue_id}_voice.wav"
            # Demucs lowers a stem that would clip in the same way.
            soundfile.write(stem_path, voice / max(1.01 * float(np.abs(voice).max()), 1), AUDIO_SAMPLE_RATE, "PCM_16")
            results[option.cue_id] = _isolated(option, context_start, stem_path)
        return results

    def isolate(self, selected: List[DialogueOption], output_dir: Path) -> Dict[str, IsolatedDialogue]:
        """Separate contextual excerpts into voice stems with stem-relative ranges.

        Model loading and stem-writing failures propagate.

        Returns:
            Cue-keyed successful stems; per-phrase separation failures are skipped.

        Raises:
            RuntimeError: If optional imports or excerpt extraction fail.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        if _runs_on_onnx():
            return self._isolate_onnx(selected, output_dir)
        try:
            import torch
            from demucs.api import Separator, save_audio
        except ImportError as error:
            raise RuntimeError(
                "Dialogue isolation needs Demucs. Download it in the Live player's Settings, "
                "or install the optional 'dialogue' dependencies."
            ) from error

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = device
        logger.info(
            "Loading Demucs htdemucs on '%s' to isolate %d selected phrase(s)", device.upper(), len(selected)
        )
        fallback_reason = None
        try:
            with MODEL_BUILD:
                separator: Any = Separator(model=DEFAULT_SEPARATOR_MODEL, device=device)
        except Exception as error:
            if device != "cuda" or not is_cuda_runtime_failure(error):
                raise
            fallback_reason = str(error)
        if fallback_reason is not None:
            separator = self._fallback_to_cpu(fallback_reason)
        results: Dict[str, IsolatedDialogue] = {}
        for option in selected:
            context_start, crop_duration = _context(option)
            with tempfile.TemporaryDirectory(prefix="clipflow_voice_") as temp_name:
                crop_path = Path(temp_name) / f"{option.cue_id}.wav"
                self._crop(option, context_start, crop_duration, crop_path)
                fallback_reason = None
                try:
                    separated = self._separate_phrase(separator, crop_path, option, crop_duration)
                except Exception as error:
                    if self._device == "cuda" and is_cuda_runtime_failure(error):
                        fallback_reason = str(error)
                    else:
                        logger.warning("Could not isolate selected phrase %s: %s", option.cue_id, error)
                        continue
                if fallback_reason is not None:
                    separator = None
                    separator = self._fallback_to_cpu(fallback_reason)
                    try:
                        separated = self._separate_phrase(separator, crop_path, option, crop_duration)
                    except Exception as error:
                        logger.warning("Could not isolate selected phrase %s: %s", option.cue_id, error)
                        continue
                stem_path = output_dir / f"{option.cue_id}_voice.wav"
                save_audio(separated["vocals"], str(stem_path), samplerate=separator.samplerate)

            results[option.cue_id] = _isolated(option, context_start, stem_path)
        return results
