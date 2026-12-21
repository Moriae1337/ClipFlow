"""Demucs separation of selected short excerpts only."""

import logging
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from clipflow.dialogue.adapters.runtime import _run, is_cuda_runtime_failure
from clipflow.dialogue.constants import (
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE,
    DEFAULT_SEPARATOR_MODEL,
    VOICE_CONTEXT_SECONDS,
)
from clipflow.dialogue.models import DialogueOption, IsolatedDialogue
from clipflow.tracing import annotate_trace, span

logger = logging.getLogger(__name__)


class DemucsDialogueSeparator:
    """Load optional separation models only when selected excerpts need isolation."""

    def __init__(self, *, runner: Optional[Callable[[list[str]], None]] = None) -> None:
        self.runner = runner if runner is not None else _run
        self._device: Optional[str] = None
        self._vocal_separator = None

    def vocals(self, audio: np.ndarray) -> np.ndarray:
        """Separate decoded stereo 44.1 kHz frames without modifying the input."""
        try:
            import torch
            import yaml
            from demucs.api import Separator
            from demucs.hf import DEFAULT_NAMESPACE, BagOfModels, hf_repo_name, load_safetensors_model
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise RuntimeError("Local vocal separation requires Demucs with safetensors support.") from error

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
        annotate_trace(device_policy="auto", device="cpu", backend="torch", fallback_reason=reason)
        return Separator(model=DEFAULT_SEPARATOR_MODEL, device="cpu")

    def _separate_phrase(
        self, separator: Any, crop_path: Path, option: DialogueOption, crop_duration: float
    ) -> dict[str, Any]:
        """Record one inference attempt without changing the excerpt's source coordinates."""
        with span("audio.separate_phrase"):
            annotate_trace(cue_id=option.cue_id, context_duration=crop_duration, device=self._device)
            logger.info("Isolating voice for %s (%.2fs including context)", option.cue_id, crop_duration)
            _, separated = separator.separate_audio_file(str(crop_path))
            return separated

    def isolate(self, selected: List[DialogueOption], output_dir: Path) -> Dict[str, IsolatedDialogue]:
        """Separate contextual excerpts into voice stems with stem-relative ranges.

        :returns: Cue-keyed successful stems; per-phrase separation failures are skipped.
        :raises RuntimeError: If optional imports or excerpt extraction fail.
        Model loading and stem-writing failures propagate.
        """
        try:
            import torch
            from demucs.api import Separator, save_audio
        except ImportError as error:
            raise RuntimeError(
                "Dialogue isolation requires the optional 'dialogue' dependencies. "
                "Install them with `uv run --extra dialogue ...`."
            ) from error

        output_dir.mkdir(parents=True, exist_ok=True)
        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = device
        logger.info(
            "Loading Demucs htdemucs on '%s' to isolate %d selected phrase(s)", device.upper(), len(selected)
        )
        annotate_trace(device_policy="auto", device=device, backend="torch")
        fallback_reason = None
        try:
            separator: Any = Separator(model=DEFAULT_SEPARATOR_MODEL, device=device)
        except Exception as error:
            if device != "cuda" or not is_cuda_runtime_failure(error):
                raise
            fallback_reason = str(error)
        if fallback_reason is not None:
            separator = self._fallback_to_cpu(fallback_reason)
        results: Dict[str, IsolatedDialogue] = {}
        for option in selected:
            context_start = max(0.0, option.source_start - VOICE_CONTEXT_SECONDS)
            context_end = min(option.source_duration, option.source_end + VOICE_CONTEXT_SECONDS)
            crop_duration = context_end - context_start
            with tempfile.TemporaryDirectory(prefix="clipflow_voice_") as temp_name:
                crop_path = Path(temp_name) / f"{option.cue_id}.wav"
                self.runner(
                    [
                        "ffmpeg",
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

            results[option.cue_id] = IsolatedDialogue(
                asset_path=str(stem_path.resolve()),
                source_start=option.source_start - context_start,
                source_end=option.source_end - context_start,
            )
        return results
