"""Spoken lines: recognition settings, transcribed segments and the inputs of a narration take."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

START_PADDING_SECONDS = 0.12
END_PADDING_SECONDS = 0.18
TRANSCRIPTION_VERSION = 1
TRANSCRIPTION_BEAM_SIZE = 5
TRANSCRIPTION_VAD_FILTER = True

DEFAULT_ASR_MODEL = "turbo"
DEFAULT_SEPARATOR_MODEL = "htdemucs"
AUDIO_CHANNELS = 2
AUDIO_SAMPLE_RATE = 44100
VOICE_CONTEXT_SECONDS = 0.8
# A cited shot at or above this measured speech share shows a talking mouth unless a line owns it.
MOSTLY_SPEECH = 0.5


@dataclass(frozen=True)
class DialogueOption:
    """A contiguous transcript phrase with original-source coordinates.

    Attributes:
        source_start: Phrase start in source-video seconds, including padding.
        source_end: Phrase end in source-video seconds, including padding.
        segment_indexes: Indexes into source_segments in original transcript order.
    """

    cue_id: str
    source_id: str
    text: str
    source_start: float
    source_end: float
    source_video_path: str
    source_duration: float
    confidence: float
    context_before: str = ""
    context_after: str = ""
    source_segments: Tuple[dict, ...] = ()
    segment_indexes: Tuple[int, ...] = ()


@dataclass(frozen=True)
class IsolatedDialogue:
    """A prepared voice stem and its phrase range.

    Attributes:
        source_start: Phrase start in seconds relative to the stem asset.
        source_end: Phrase end in seconds relative to the stem asset.
    """

    asset_path: str
    source_start: float
    source_end: float


class WordTimestamp(BaseModel):
    """Schema for a single word with microsecond start and end timestamps."""

    word: str = Field(..., description="Transcribed word text")
    start: float = Field(..., description="Start timestamp in seconds")
    end: float = Field(..., description="End timestamp in seconds")
    probability: float = Field(default=1.0, description="Confidence score (0.0 to 1.0)")


class SpeechSegment(BaseModel):
    """Schema for a sentence/phrase segment with word-level timestamps."""

    text: str = Field(..., description="Full text of sentence or phrase")
    start: float = Field(..., description="Segment start timestamp in seconds")
    end: float = Field(..., description="Segment end timestamp in seconds")
    words: List[WordTimestamp] = Field(default_factory=list, description="Word-level timestamps")


class SpeechAnalysis(BaseModel):
    """Complete speech recognition analysis container for audio or video files."""

    file_path: str = Field(..., description="Source audio/video file path")
    language: str = Field(default="en", description="Detected or specified speech language")
    duration: float = Field(..., description="Total audio duration in seconds")
    segments: List[SpeechSegment] = Field(default_factory=list, description="List of speech segments")


Cloud = Literal["elevenlabs", "gemini", "fish"]


class Phrase(BaseModel):
    """One complete WAV or one utterance, followed by optional silence in seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    text: str = Field(default="", max_length=2500)
    wav: Optional[str] = Field(default=None, min_length=1)
    pause: float = Field(default=0, ge=0, le=60)


class Narration(BaseModel):
    """Render ordered phrases to independent assets on a 48 kHz timeline."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    provider: Literal["wav", "windows", "elevenlabs", "gemini", "fish"]
    phrases: list[Phrase] = Field(min_length=1, max_length=100)
    voice: Optional[str] = Field(default=None, min_length=1, max_length=200)
    model: Optional[str] = Field(default=None, min_length=1, max_length=120)
    start: float = Field(default=0, ge=0, le=3600)
    reuse: bool = True
    preview: bool = False
    allow_cloud: Optional[Cloud] = None
    reference_wav: Optional[str] = Field(default=None, min_length=1,
        description="Approved workspace WAV uploaded to Fish Audio instead of a voice ID.")
    reference_text: Optional[str] = Field(default=None, min_length=1, max_length=2500,
        description="Exact transcript of the Fish Audio reference clip.")

    @model_validator(mode="after")
    def check_inputs(self):
        """Reject ambiguous input before calling a provider."""
        if self.reference_wav is not None or self.reference_text is not None:
            if self.provider != "fish" or self.voice or not self.reference_wav or not (self.reference_text or "").strip():
                raise ValueError("Use reference_wav and reference_text together for Fish Audio without a voice ID.")
        if self.preview and (len(self.phrases) != 1 or len(self.phrases[0].text) > 240):
            raise ValueError("Preview one phrase of up to 240 characters.")
        if self.provider == "wav":
            if self.voice or self.model or any(not p.wav for p in self.phrases):
                raise ValueError("Supply one WAV per phrase without a voice or model.")
        elif any(p.wav or not p.text.strip() for p in self.phrases):
            raise ValueError("Supply nonempty text without WAV paths for synthesis.")
        if self.provider == "windows" and self.model:
            raise ValueError("Windows uses System.Speech. Select a voice only.")
        if self.provider not in ("windows", "wav") and self.allow_cloud != self.provider:
            raise ValueError("External synthesis requires explicit approval for this provider.")
        if self.allow_cloud and self.allow_cloud != self.provider:
            raise ValueError("Mismatched provider approval.")
        return self
