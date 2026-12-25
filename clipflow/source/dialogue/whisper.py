"""Faster-Whisper speech recognition engine."""

import logging
import os
import tempfile
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, cast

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


class SpeechAnalysisCache(Protocol):
    """Reuse recognition results without depending on video cache implementation."""

    def speech_for(
        self,
        video_path: Path,
        settings: dict,
        transcribe: Callable[[], Optional[SpeechAnalysis]],
    ) -> Optional[SpeechAnalysis]:
        """Return retained speech or call recognition once on a cache miss."""
        ...


logger = logging.getLogger(__name__)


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

    def transcription_settings(self, language: Optional[str], word_timestamps: bool) -> dict:
        """Describe inputs that affect a reusable recognition result."""
        return {
            "version": TRANSCRIPTION_VERSION,
            "model": self._model_size,
            "language": language,
            "word_timestamps": word_timestamps,
            "beam_size": TRANSCRIPTION_BEAM_SIZE,
            "vad_filter": TRANSCRIPTION_VAD_FILTER,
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

    def extract_speech_timestamps(
        self,
        file_path: str,
        language: Optional[str] = None,
        word_timestamps: bool = True,
    ) -> SpeechAnalysis:
        """Recognize segments and optional words on the input media's time axis.

        Args:
            language: Language code, or None for automatic detection.

        Returns:
            Transcript with all timestamps and duration in seconds.

        Raises:
            FileNotFoundError: If the media file does not exist.
            RuntimeError: If model initialization failed.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Media file '{file_path}' not found for speech extraction.")

        if not self._initialized:
            self.lazy_load()

        if self._model is None:
            raise RuntimeError(
                f"FasterWhisper ASR engine ('{self._model_size}') failed to initialize. "
                "Check dependencies and CTranslate2/WhisperModel configuration."
            )

        while True:
            try:
                return self._transcribe(file_path, language, word_timestamps)
            except Exception as error:
                if self._device != "cuda" or not is_cuda_runtime_failure(error):
                    raise
                fallback_reason = str(error)
            # Leave the exception scope so its traceback cannot retain the GPU generator.
            self._fallback_to_cpu(fallback_reason)

    def _transcribe(self, file_path: str, language: Optional[str], word_timestamps: bool) -> SpeechAnalysis:
        """Consume one complete transcript before exposing or caching any segments."""
        segments_gen, info = self._model.transcribe(
            file_path,
            language=language,
            word_timestamps=word_timestamps,
            beam_size=TRANSCRIPTION_BEAM_SIZE,
            vad_filter=TRANSCRIPTION_VAD_FILTER,
        )

        speech_segments = []

        for seg in segments_gen:
            words = []
            if word_timestamps and hasattr(seg, "words") and seg.words:
                for w in seg.words:
                    words.append(
                        WordTimestamp(
                            word=w.word.strip(),
                            start=float(w.start),
                            end=float(w.end),
                            probability=float(w.probability),
                        )
                    )

            speech_segments.append(
                SpeechSegment(
                    text=seg.text.strip(),
                    start=float(seg.start),
                    end=float(seg.end),
                    words=words,
                )
            )

        return SpeechAnalysis(
            file_path=file_path,
            language=info.language,
            duration=float(info.duration),
            segments=speech_segments,
        )


class SourceDialogueTranscriber:
    """Recognize source speech once and reuse it across different edit plans."""

    def __init__(
        self,
        cache: Optional[SpeechAnalysisCache] = None,
        language: Optional[str] = None,
        *,
        runner: Optional[Callable[[list[str]], None]] = None,
        engine: Any = None,
    ) -> None:
        self.cache = cache
        self.language = language
        self._owns_engine = engine is None
        # Construction is cheap; model weights are loaded only on a cache miss.
        self.engine = engine if engine is not None else FasterWhisperEngine(model_size=DEFAULT_ASR_MODEL)
        self.runner = runner if runner is not None else run_checked

    def close(self) -> None:
        """Release only the engine created by this transcriber, leaving borrowed engines intact."""
        if self._owns_engine:
            self.engine.close()

    def transcribe(self, video_path: str) -> Optional[SpeechAnalysis]:
        """Recognize source speech, reusing a cache keyed by recognition settings.

        Recognition failures propagate.

        Returns:
            Source-coordinate transcript, or None when audio extraction fails.
        """
        if self.cache is None:
            return self._transcribe(video_path)
        return self.cache.speech_for(
            Path(video_path),
            self.engine.transcription_settings(self.language, word_timestamps=True),
            lambda: self._transcribe(video_path),
        )

    def _transcribe(self, video_path: str) -> Optional[SpeechAnalysis]:
        """Extract full source audio and recognize it, skipping unreadable audio."""
        with tempfile.TemporaryDirectory(prefix="clipflow_dialogue_") as temp_name:
            extracted = Path(temp_name) / "source.wav"
            try:
                self.runner(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-i",
                        video_path,
                        "-map",
                        "0:a:0",
                        "-vn",
                        "-ac",
                        str(AUDIO_CHANNELS),
                        "-ar",
                        str(AUDIO_SAMPLE_RATE),
                        str(extracted),
                    ]
                )
            except RuntimeError as error:
                logger.warning("Skipping dialogue in %s: no readable audio track (%s)", video_path, error)
                return None
            analysis = self.engine.extract_speech_timestamps(
                str(extracted),
                language=self.language,
                word_timestamps=True,
            )
            analysis.file_path = str(Path(video_path).resolve())
            return analysis
