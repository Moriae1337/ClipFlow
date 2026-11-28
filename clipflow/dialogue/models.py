"""Dialogue values independent of transcription and separation tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from clipflow.contracts.speech import SpeechAnalysis


@dataclass(frozen=True)
class DialogueOption:
    """A contiguous transcript phrase with original-source coordinates.

    :ivar source_start: Phrase start in source-video seconds, including padding.
    :ivar source_end: Phrase end in source-video seconds, including padding.
    :ivar segment_indexes: Indexes into source_segments in original transcript order.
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

    :ivar source_start: Phrase start in seconds relative to the stem asset.
    :ivar source_end: Phrase end in seconds relative to the stem asset.
    """

    asset_path: str
    source_start: float
    source_end: float


SourceTranscripts = Mapping[str, Union[SpeechAnalysis, Exception, None]]


@dataclass(frozen=True)
class DialoguePhraseSpan:
    """A contiguous phrase in source seconds, retaining original segment indexes."""

    indexes: tuple[int, ...]
    text: str
    start: float
    end: float
    confidence: float
    word_range: Optional[tuple[int, int]] = None


class CueUnderstanding(BaseModel):
    """One phrase's meaning and the selected evidence needed to understand it."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    cue_id: str = Field(min_length=1)
    meaning: str = Field(min_length=1)
    context_cue_ids: list[str]
    context_unit_ids: list[str]
    context_explanation: str = Field(min_length=1)
    unresolved_context: list[str]


class DialogueClarityAudit(BaseModel):
    """A proposed audience takeaway and phrase-by-phrase context assessment."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    audience_takeaway: str = Field(min_length=1)
    beats: list[CueUnderstanding]


class DialogueMomentProposal(BaseModel):
    """A model-proposed contiguous excerpt with explicit listener-context claims."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    segment_indexes: list[StrictInt] = Field(min_length=1, max_length=40)
    word_range: Optional[list[StrictInt]] = Field(default=None, min_length=2, max_length=2)
    meaning: str = Field(min_length=1, max_length=1200)
    context_status: Literal["standalone", "requires_context", "uncertain"]
    context_segment_indexes: list[StrictInt] = Field(max_length=40)
    context_explanation: str = Field(min_length=1, max_length=1200)


class DialogueMomentSelection(BaseModel):
    """Bounded source-moment alternatives, not a final voice story."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "insufficient_context"]
    moments: list[DialogueMomentProposal] = Field(max_length=12)


@dataclass(frozen=True)
class DialogueMoment:
    """An exact original excerpt with unverified model context assessments."""

    option: DialogueOption
    meaning: str
    context_status: str
    context_segment_indexes: tuple[int, ...]
    context_explanation: str


class DialogueSequenceSelection(BaseModel):
    """Alternative ordered voice proposals with explicit listener-context claims."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "insufficient_context"]
    explanation: str = Field(min_length=1, max_length=2000)
    proposals: list[DialogueClarityAudit] = Field(max_length=3)


class VocalDeliveryObservation(BaseModel):
    """Audible delivery of one exact original-mix source excerpt, with uncertainty."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    description: str = Field(min_length=1, max_length=2000)
    intelligibility: Literal["clear", "partly_masked", "uncertain"]
    uncertainty: list[str] = Field(max_length=20)


class DialogueFitAssessment(BaseModel):
    """An editorial fit hypothesis and preferred region on the original music clock."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)
    proposal_index: int = Field(ge=0)
    verdict: Literal["fit", "needs_audition", "reject"]
    relation: Literal["reinforce", "contrast"]
    reason: str = Field(min_length=1, max_length=2000)
    region_start: Optional[float] = Field(ge=0)
    region_end: Optional[float] = Field(gt=0)


class DialogueMusicFit(BaseModel):
    """A bounded comparison of unchanged voice proposals on one fixed music window."""

    model_config = ConfigDict(extra="forbid", strict=True)
    selected_proposal: Optional[int] = Field(ge=0)
    assessments: list[DialogueFitAssessment] = Field(max_length=3)


class RetrievedMomentProposal(DialogueMomentProposal):
    """An original excerpt proposal scoped to one supplied transcript revision."""

    transcript_id: str = Field(min_length=1)


class RetrievedMomentSelection(BaseModel):
    """Alternative excerpt proposals grounded in retrieved transcript evidence."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "insufficient_context"]
    moments: list[RetrievedMomentProposal] = Field(max_length=12)


class ConversationSummary(BaseModel):
    """One line on what is said in one supplied conversation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    conversation: StrictInt = Field(ge=0)
    summary: str = Field(min_length=1, max_length=160)


class ConversationSummaries(BaseModel):
    """Summaries of every supplied conversation, in supplied order."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    summaries: list[ConversationSummary] = Field(max_length=200)


class ConversationChoice(BaseModel):
    """One conversation of one transcript worth reading in full for the brief."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    transcript_id: str = Field(min_length=1)
    conversation: StrictInt = Field(ge=0)
    reason: str = Field(min_length=1, max_length=300)


class ConversationPick(BaseModel):
    """Conversations to read in full, chosen from a map of summaries."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "needs_brief"]
    picks: list[ConversationChoice] = Field(max_length=20)
    explanation: str = Field(min_length=1, max_length=1000)


class DialogueQueryPlan(BaseModel):
    """A bounded keyword-search plan, not invented source quotations."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "needs_brief"]
    queries: list[str] = Field(max_length=3)
    explanation: str = Field(min_length=1, max_length=1000)
