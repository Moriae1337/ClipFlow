"""Lightweight catalog planning requests and model responses."""

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from clipflow.contracts.retiming import Ramp
from clipflow.contracts.search import MAX_QUERY_CHARS
from clipflow.contracts.sequence import (
    MAX_NEED_PURPOSE_CHARS,
    MAX_NEEDS_PER_CHAPTER,
    MAX_SEQUENCE_CHAPTERS,
    MAX_SEQUENCE_PARTS,
)


class SequenceNeed(BaseModel):
    """One ordered editorial need grounded in exact catalog observations."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    purpose: str = Field(min_length=1, max_length=MAX_NEED_PURPOSE_CHARS)
    visual_query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    supporting_shot_ids: List[str] = Field(min_length=1, max_length=8)
    ramp: Optional[Ramp] = None
    # How strongly search prefers measured movement: action more, calm not at all.
    motion: Literal["action", "calm", "any"] = "any"
    # True only for a shot that sets place, time or aftermath the focus cannot show.
    context: bool = False


class SequenceNeeds(BaseModel):
    """A bounded visual outline supported by the available described footage."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "insufficient_context"]
    summary: str = Field(min_length=1, max_length=1200)
    parts: List[SequenceNeed] = Field(max_length=8)


class SequenceChapter(BaseModel):
    """One editorial purpose containing multiple ordered concrete visual needs."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    purpose: str = Field(min_length=1, max_length=600)
    duration_budget_seconds: float = Field(gt=0)
    needs: List[SequenceNeed] = Field(min_length=1, max_length=MAX_NEEDS_PER_CHAPTER)


class SequenceOutline(BaseModel):
    """An ordered chapter outline, independent of the final timed clip count."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "insufficient_context"]
    summary: str = Field(min_length=1, max_length=1200)
    # Who or what the brief is about, as a viewer would search for it; empty skips the focus check.
    focus: List[str] = Field(default_factory=list, max_length=6)
    chapters: List[SequenceChapter] = Field(max_length=MAX_SEQUENCE_CHAPTERS)


class VoiceVisualAnchor(BaseModel):
    """A required visual need at the start of an unchanged voice-over cue."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    cue_id: str = Field(min_length=1)
    part_index: int = Field(ge=0, strict=True)
    treatment: Literal["voice_over"] = "voice_over"
    # The model's first-phrase mark; code checks it against word boundaries and falls back silently.
    sync_until_text: Optional[str] = Field(default=None, max_length=300)


class DialogueVisualOutline(BaseModel):
    """A catalog outline carrying every locked original-source voice obligation."""

    model_config = ConfigDict(extra="forbid")
    outline: SequenceOutline
    anchors: List[VoiceVisualAnchor] = Field(max_length=96)


class VoiceStart(BaseModel):
    """A locked voice-over cue whose voice starts under this need."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    cue_id: str = Field(min_length=1)
    # The model's first-phrase mark; code checks it against word boundaries and falls back silently.
    sync_until_text: Optional[str] = Field(default=None, max_length=300)


class PhraseStart(BaseModel):
    """A later phrase of a locked cue that begins while this need is on screen."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    cue_id: str = Field(min_length=1)
    phrase_index: int = Field(ge=1, strict=True)


class VoiceNeed(SequenceNeed):
    """One ordered visual need that may open locked voice cues."""

    voice_starts: List[VoiceStart] = Field(default_factory=list, max_length=8)
    # Live c00e ch1: a 28 s cue was anchored only at its start, so "Senbon Zakura" played over Ichigo.
    phrase_starts: List[PhraseStart] = Field(default_factory=list, max_length=8)


class VoiceChapter(SequenceChapter):
    """One editorial purpose whose needs may open locked voice cues."""

    needs: List[VoiceNeed] = Field(min_length=1, max_length=8)


# Live 26092e2e: with a separate anchor list the model kept old part numbers after adding needs;
# each cue now sits inside its need and code counts the numbers.
class VoiceOutline(SequenceOutline):
    """An ordered chapter outline whose needs carry their own voice cue starts."""

    chapters: List[VoiceChapter] = Field(max_length=8)


class DialogueTrimDecision(BaseModel):
    """Whether sampled actual-trim frames support their visual and voice-over need."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    part_index: int = Field(ge=0, strict=True)
    verdict: Literal["supported", "uncertain", "rejected"]
    reason: str = Field(min_length=1, max_length=1200)
    # Live 73b64c1c: two characters talked on screen with no voice; only a visible talking face
    # with transcript speech is a fault, so the audit says whether one is there.
    talking_mouth: Literal["yes", "no", "unclear"] = "unclear"


class DialogueTrimAudit(BaseModel):
    """Complete sampled-frame review of the actual final visual trims."""

    model_config = ConfigDict(extra="forbid")
    decisions: List[DialogueTrimDecision] = Field(max_length=64)


class AssemblyReason(BaseModel):
    """Editorial purpose and transition for one global need in a selected assignment."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    part_index: int = Field(ge=0, strict=True)
    purpose: str = Field(min_length=1, max_length=600)
    transition_reason: str = Field(min_length=1, max_length=600)


class AssemblyDecision(BaseModel):
    """Whole-outline editorial choice among locally feasible complete assignments."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "insufficient_context"]
    proposal_index: Optional[int] = Field(ge=0, strict=True)
    summary: str = Field(min_length=1, max_length=1200)
    reasons: List[AssemblyReason] = Field(max_length=MAX_SEQUENCE_PARTS)
