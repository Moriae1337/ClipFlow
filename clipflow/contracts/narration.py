"""Inputs for one ordered narration take."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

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

    @model_validator(mode="after")
    def check_inputs(self):
        """Reject ambiguous input before calling a provider."""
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
