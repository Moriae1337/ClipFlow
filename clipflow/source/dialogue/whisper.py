"""Faster-Whisper speech recognition engine."""

import logging
import os
import tempfile
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, Optional, cast

from clipflow.core.contracts.sound.speech import (
    AUDIO_CHANNELS,
    AUDIO_SAMPLE_RATE,
    DEFAULT_ASR_MODEL,
    TRANSCRIPTION_BEAM_SIZE,
    TRANSCRIPTION_VAD_FILTER,
    TRANSCRIPTION_VERSION,
    SpeechAnalysis,
    SpeechSegment,
    WordTimestamp,
)
from clipflow.core.hardware import is_cuda_runtime_failure
from clipflow.core.processes import run_checked

logger = logging.getLogger(__name__)
_TRANSCRIPTION_OPTIONS = dict(
    language=None, word_timestamps=True, beam_size=TRANSCRIPTION_BEAM_SIZE, vad_filter=TRANSCRIPTION_VAD_FILTER,
)


def _configure_cuda_libraries() -> None:
    """Expose Windows CUDA 12 DLLs bundled with the optional PyTorch installation."""
    if os.name != "nt":
        return
    try:
        library_dir = cast(Path, distribution("torch").locate_file("torch/lib"))
    except PackageNotFoundError:
        return
    # CTranslate2 loads CUDA DLLs by name; the NVIDIA driver alone does not supply them.
    if not (library_dir / "cublas64_12.dll").is_file():
        return
    paths = os.environ.get("PATH", "").split(os.pathsep)
    if str(library_dir) not in paths:
        os.environ["PATH"] = os.pathsep.join([str(library_dir), *paths])


class FasterWhisperEngine:
    """Recognize speech with word timestamps using a lazily loaded model."""

    def __init__(self, model_size: str = DEFAULT_ASR_MODEL) -> None:
        self._model: Any = None
        self._model_size = model_size
        self._initialized = False
        self._device: Optional[str] = None

    def close(self) -> None:
        """Release model references, retaining the selected device for later reuse."""
        self._model = None
        self._initialized = False

    def lazy_load(self) -> None:
        """Attempt model initialization once, logging failures for later reporting."""
        if self._initialized:
            return

        self._initialized = True
        try:
            _configure_cuda_libraries()
            logger.info("Loading Faster-Whisper ASR model ('%s')...", self._model_size)
            device = self._device or ("cuda" if self.has_cuda() else "cpu")
            fallback_reason = None
            try:
                self._load_model(device)
            except Exception as error:
                if device != "cuda" or not is_cuda_runtime_failure(error):
                    raise
                fallback_reason = str(error)
            if fallback_reason is not None:
                self._fallback_to_cpu(fallback_reason)
        except Exception as e:
            logger.warning("Faster-Whisper initialization warning: %s", e)

    def _load_model(self, device: str) -> None:
        """Load the model using the precision appropriate for the selected backend."""
        from faster_whisper import WhisperModel

        compute_type = "float16" if device == "cuda" else "int8"
        self._model = WhisperModel(self._model_size, device=device, compute_type=compute_type)
        self._device = device
        logger.info("Faster-Whisper ASR model loaded on '%s' (%s).", device.upper(), compute_type)

    def _fallback_to_cpu(self, reason: str) -> None:
        """Release the failed GPU model before allocating its CPU replacement."""
        self._model = None
        self._device = "cpu"
        logger.warning("Faster-Whisper CPU fallback: %s", reason)
        self._load_model("cpu")

    def transcription_settings(self) -> dict:
        """Describe inputs that affect a reusable recognition result."""
        return {
            "version": TRANSCRIPTION_VERSION,
            "model": self._model_size,
            **_TRANSCRIPTION_OPTIONS,
            "audio_channels": AUDIO_CHANNELS,
            "audio_sample_rate": AUDIO_SAMPLE_RATE,
        }

    def has_cuda(self) -> bool:
        """Check GPU visibility through the inference backend, independently of PyTorch."""
        try:
            import ctranslate2

            return ctranslate2.get_cuda_device_count() > 0
        except ImportError:
            return False

    def transcribe_video(self, video: Path) -> Optional[SpeechAnalysis]:
        """Recognize the first audio track, returning None only if extraction fails."""
        with tempfile.TemporaryDirectory(prefix="clipflow_dialogue_") as directory:
            audio = Path(directory) / "source.wav"
            try:
                run_checked([
                    "ffmpeg", "-nostdin", "-y", "-i", str(video), "-map", "0:a:0", "-vn",
                    "-ac", str(AUDIO_CHANNELS), "-ar", str(AUDIO_SAMPLE_RATE), str(audio),
                ])
            except RuntimeError as error:
                logger.warning("Skipping dialogue in %s: no readable audio track (%s)", video, error)
                return None
            return self.extract_speech_timestamps(str(audio))

    def extract_speech_timestamps(self, file_path: str) -> SpeechAnalysis:
        """Recognize segments and words on the input media's time axis in seconds."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Media file '{file_path}' not found for speech extraction.")

        self.lazy_load()

        if self._model is None:
            raise RuntimeError(
                f"FasterWhisper ASR engine ('{self._model_size}') failed to initialize. "
                "Check dependencies and CTranslate2/WhisperModel configuration."
            )

        while True:
            try:
                return self._transcribe(file_path)
            except Exception as error:
                if self._device != "cuda" or not is_cuda_runtime_failure(error):
                    raise
                fallback_reason = str(error)
            # Leave the exception scope so its traceback cannot retain the GPU generator.
            self._fallback_to_cpu(fallback_reason)

    def _transcribe(self, file_path: str) -> SpeechAnalysis:
        """Consume one complete transcript before exposing or caching any segments."""
        segments_gen, info = self._model.transcribe(file_path, **_TRANSCRIPTION_OPTIONS)

        segments = []
        for segment in segments_gen:
            words = [WordTimestamp(word=w.word.strip(), start=float(w.start), end=float(w.end),
                                   probability=float(w.probability)) for w in getattr(segment, "words", None) or ()]
            segments.append(SpeechSegment(text=segment.text.strip(), start=float(segment.start),
                                          end=float(segment.end), words=words))
        return SpeechAnalysis(file_path=file_path, language=info.language, duration=float(info.duration),
                              segments=segments)
