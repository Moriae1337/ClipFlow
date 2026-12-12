"""Immutable structural manifest and bounded overview values for hierarchical source context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from clipflow.contracts.search import MAX_QUERY_CHARS


@dataclass(frozen=True)
class BlockRecipe:
    """Deterministic time-blocking parameters for source-context manifests."""

    version: str = "time-blocks-v1"
    min_block_seconds: int = 120
    max_blocks: int = 32


@dataclass(frozen=True)
class ManifestShot:
    """Prepared shot bounds on the original source-video clock."""

    shot_id: str
    source_start: float
    source_end: float


@dataclass(frozen=True)
class ManifestSpeechSegment:
    """Prepared transcript segment bounds on the original source-video clock."""

    segment_index: int
    start: float
    end: float


@dataclass(frozen=True)
class BlockCoverage:
    """Measured visual and speech coverage metrics inside one navigation block."""

    shot_count: int
    described_shot_count: int
    undescribed_shot_count: int
    overlapping_shot_count: int
    described_overlapping_shot_count: int
    shot_covered_seconds: float
    described_shot_covered_seconds: float
    unindexed_seconds: float
    has_transcript: bool
    segment_count: int
    overlapping_segment_count: int
    speech_covered_seconds: float
    limitations: Tuple[str, ...]


@dataclass(frozen=True)
class SourceBlock:
    """One deterministic navigation block referencing unchanged source IDs."""

    block_id: str
    block_index: int
    start: float
    end: float
    shot_ids: Tuple[str, ...]
    overlapping_shot_ids: Tuple[str, ...]
    ready_description_keys: Tuple[Tuple[str, str, str], ...]
    segment_indexes: Tuple[int, ...]
    overlapping_segment_indexes: Tuple[int, ...]
    coverage: BlockCoverage


@dataclass(frozen=True)
class BlockManifest:
    """Complete deterministic structural map over one source analysis revision."""

    manifest_id: str
    source_id: str
    analysis_id: str
    transcript_id: Optional[str]
    source_duration: float
    block_width: int
    recipe: BlockRecipe
    blocks: Tuple[SourceBlock, ...]
    total_shots: int
    total_described_shots: int
    total_segments: int


class OverviewClaim(BaseModel):
    """One grounded factual claim anchored to supplied block evidence."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim: str = Field(min_length=1, max_length=240)
    shot_ids: List[str] = Field(default_factory=list, max_length=16)
    description_keys: List[List[str]] = Field(default_factory=list, max_length=16)
    segment_indexes: List[int] = Field(default_factory=list, max_length=32)


class BlockSummaryResponse(BaseModel):
    """Bounded block or leaf summary grounded strictly in supplied block records."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    summary: str = Field(min_length=1, max_length=512)
    uncertainty: str = Field(min_length=1, max_length=240)
    claims: List[OverviewClaim] = Field(min_length=1, max_length=12)


@dataclass(frozen=True)
class BlockShotObservation:
    """Prepared ready shot description inside one source block."""

    shot_id: str
    description_key: Tuple[str, str, str]
    source_start: float
    source_end: float
    description: Dict[str, Any]


@dataclass(frozen=True)
class BlockTranscriptLine:
    """Prepared original speech segment inside one source block."""

    segment_index: int
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class BlockOverview:
    """Validated summary, grounded claims and coverage for one block."""

    block: SourceBlock
    status: Literal["summarized", "unexplored"]
    summary: str
    uncertainty: str
    claims: Tuple[OverviewClaim, ...]
    evidence_digest: str
    leaf_pages: int
    rollup_levels: int
    model_dispatches: int
    cache_hits: int


@dataclass(frozen=True)
class SourceOverview:
    """Complete bounded overview and root digest over one BlockManifest."""

    overview_digest: str
    recipe_version: str
    manifest: BlockManifest
    blocks: Tuple[BlockOverview, ...]


@dataclass(frozen=True)
class SourceOverviewResult:
    """Outcome of preparing a cacheable source overview under a run ledger."""

    status: Literal["ready", "model_budget_exhausted", "context_budget_exceeded", "invalid_model_output"]
    overview: Optional[SourceOverview]
    completed_block_ids: Tuple[str, ...]
    missing_block_ids: Tuple[str, ...]
    model_dispatches: int
    cache_hits: int
    error: Optional[str] = None


class BlockSelectionResponse(BaseModel):
    """Brief-guided initial block selection without invented source intervals."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "insufficient_context"]
    rationale: str = Field(min_length=1, max_length=600)
    selected_block_ids: List[str] = Field(default_factory=list, max_length=32)
    local_search_queries: List[str] = Field(default_factory=list, max_length=8)


@dataclass(frozen=True)
class SelectionScope:
    """Job-local block selection preserving separate initial and expanded scopes."""

    selection_id: str
    brief: str
    overview_digest: str
    initial_block_ids: Tuple[str, ...]
    expanded_block_ids: Tuple[str, ...]
    expansion_reason: Optional[str]
    rationale: str
    local_search_queries: Tuple[str, ...]

    @property
    def active_block_ids(self) -> Tuple[str, ...]:
        """Return initial blocks followed by any explicitly appended expansion blocks."""
        return self.initial_block_ids + self.expanded_block_ids


@dataclass(frozen=True)
class ScopedVisualSearchResult:
    """Visual search hits bounded to a selection scope before ranking."""

    scope: SelectionScope
    query: str
    scoped_shot_ids: Tuple[str, ...]
    hits: Tuple[Dict[str, Any], ...]


@dataclass(frozen=True)
class ScopedDialogueResult:
    """Materialized dialogue excerpts retrieved across explicit paged speech windows."""

    status: Literal[
        "candidates_ready",
        "insufficient_context",
        "no_speech_in_scope",
        "evidence_budget_exceeded",
        "model_budget_exhausted",
    ]
    scope: SelectionScope
    page_count: int
    pages_dispatched: int
    windows_total: int
    excerpts: Tuple[Tuple[Any, Any], ...]
    model_dispatches: int
    cache_hits: int
    evidence: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class MacroChapterPlan(BaseModel):
    """One macro chapter allocation over source time blocks and locked voice cues."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    purpose: str = Field(min_length=1, max_length=600)
    duration_weight: float = Field(gt=0)
    allowed_block_ids: List[str] = Field(min_length=1, max_length=32)
    search_needs: List[str] = Field(min_length=1, max_length=8)
    cue_ids: List[str] = Field(default_factory=list, max_length=96)


class MacroPlanResponse(BaseModel):
    """Bounded global chapter plan grounded in compact overview blocks."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "insufficient_context"]
    summary: str = Field(min_length=1, max_length=1200)
    chapters: List[MacroChapterPlan] = Field(max_length=8)


class ChapterDetailNeed(BaseModel):
    """One concrete visual need grounded in ready shots of a chapter's allowed blocks."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    purpose: str = Field(min_length=1, max_length=600)
    visual_query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    supporting_shot_ids: List[str] = Field(min_length=1, max_length=8)
    motion: Literal["action", "calm", "any"] = "any"
    anchored_cue_ids: List[str] = Field(default_factory=list, max_length=96)


class ChapterDetailResponse(BaseModel):
    """Chapter-scoped visual needs and local voice-over anchors."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "insufficient_context"]
    chapter_summary: str = Field(min_length=1, max_length=600)
    needs: List[ChapterDetailNeed] = Field(max_length=8)


@dataclass(frozen=True)
class MacroOutlineResult:
    """Outcome of hierarchical macro-to-detail outline planning under a run ledger."""

    status: Literal[
        "ready",
        "insufficient_context",
        "model_budget_exhausted",
        "context_budget_exceeded",
        "invalid_model_output",
    ]
    prepared_outline: Optional[Dict[str, Any]]
    macro_plan: Optional[MacroPlanResponse]
    chapter_details: Tuple[ChapterDetailResponse, ...]
    model_dispatches: int
    cache_hits: int
    insufficient_chapter_indexes: Tuple[int, ...] = ()
    error: Optional[str] = None
