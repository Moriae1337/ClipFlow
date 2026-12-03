"""Bind retrieved proposals to original transcript spans and time budgets."""

import math
from typing import Mapping

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.constants import VOICE_BUDGET_TOLERANCE_SECONDS
from clipflow.dialogue.models import (
    DialoguePhraseSpan,
    RetrievedMomentProposal,
)
from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy
from clipflow.dialogue.preparation.validation import validate_transcript
from clipflow.dialogue.retrieval.validation import (
    validate_retrieved_references,
)
from clipflow.dialogue.speakers import transcript_digest


class ExcerptsOverBudget(ValueError):
    """Every proposed moment ran past the voice budget."""


def _inside_one_window(request: ModelRequest, transcript_id: str, indexes: tuple[int, ...]) -> bool:
    """Check that every index belongs to one supplied evidence window of that transcript."""
    wanted = set(indexes)
    return any(
        window["transcript_id"] == transcript_id
        and wanted <= {row["segment_index"] for row in window["segments"]}
        for window in request.storyboard["evidence"]["windows"]
    )


def _with_earlier_context(
    request: ModelRequest,
    proposal: RetrievedMomentProposal,
    analysis: SpeechAnalysis,
    policy: DialoguePhrasePolicy,
    budget: float,
) -> RetrievedMomentProposal:
    """Make required earlier speech audible by joining it when adjacent, supplied and within budget."""
    indexes = proposal.segment_indexes
    earlier = sorted(i for i in proposal.context_segment_indexes if i < indexes[0])
    if not earlier or proposal.word_range is not None or earlier != list(range(earlier[0], indexes[0])):
        return proposal
    extended = tuple(range(earlier[0], indexes[-1] + 1))
    if not _inside_one_window(request, proposal.transcript_id, extended):
        return proposal
    if any(not analysis.segments[i].text.strip() for i in extended):
        return proposal
    span = policy.span_for(analysis, extended)
    if span.end - span.start > budget:
        return proposal
    remaining = [i for i in proposal.context_segment_indexes if i not in extended]
    return proposal.model_copy(
        update=dict(
            segment_indexes=list(extended),
            context_segment_indexes=remaining,
            context_status=proposal.context_status if remaining else "standalone",
        )
    )


def materialize_retrieved_excerpts(
    request: ModelRequest,
    raw: str,
    transcripts: Mapping[str, tuple[str, SpeechAnalysis]],
) -> list[tuple[RetrievedMomentProposal, DialoguePhraseSpan]]:
    """Resolve proposals against original revisions without certifying meaning.

    :param transcripts: Transcript ID mapped to source ID and original analysis.
    :returns: Proposal/span pairs in model response order; required adjacent earlier
        context is joined into the excerpt, and resulting duplicates keep their first position.
        Moments longer than the voice budget are left out.
    :raises ExcerptsOverBudget: Every moment was longer than the voice budget.
    """
    selection = validate_retrieved_references(request, raw)

    checked = validate_retrieved_sources(request, transcripts)
    budget = request.storyboard["voice_budget_seconds"]

    policy = DialoguePhrasePolicy()
    result: list[tuple[RetrievedMomentProposal, DialoguePhraseSpan]] = []
    seen: set[tuple] = set()
    too_long: list[str] = []

    for proposal in selection.moments:
        analysis = checked[proposal.transcript_id]
        # Stories reject excerpts whose required earlier speech is not itself a heard cue.
        proposal = _with_earlier_context(request, proposal, analysis, policy, budget)
        indexes = tuple(proposal.segment_indexes)
        key = (proposal.transcript_id, indexes, tuple(proposal.word_range or ()))
        if key in seen:
            continue
        seen.add(key)

        if any(not analysis.segments[index].text.strip() for index in indexes):
            raise ValueError("Selected excerpt contains empty speech")

        word_range = (
            (proposal.word_range[0], proposal.word_range[1]) if proposal.word_range is not None else None
        )
        span = policy.span_for(analysis, indexes, word_range=word_range)
        if not 0 <= span.start < span.end <= analysis.duration:
            raise ValueError("Invalid original excerpt interval")
        if span.end - span.start > budget:
            # Live 260a1aad: one 16.6 s moment of seven stopped a 16 s edit; drop it, keep the rest.
            too_long.append(f"segments {list(indexes)} last {span.end - span.start:.1f} s")
            continue

        result.append((proposal, span))

    if too_long and not result:
        raise ExcerptsOverBudget(
            f"Every moment exceeds the voice budget of {budget} s ({'; '.join(too_long)}); choose fewer segments"
        )
    return result


def validate_retrieved_sources(
    request: ModelRequest,
    transcripts: Mapping[str, tuple[str, SpeechAnalysis]],
) -> dict[str, SpeechAnalysis]:
    """Check original revisions and evidence before or after provider dispatch."""
    budget = request.storyboard["voice_budget_seconds"]
    target = request.storyboard["target_duration_seconds"]
    for value in (budget, target):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Durations must be finite positive numbers")
    if budget > target + VOICE_BUDGET_TOLERANCE_SECONDS:
        raise ValueError("Voice budget cannot exceed target duration")

    checked: dict[str, SpeechAnalysis] = {}

    for window in request.storyboard["evidence"]["windows"]:
        transcript_id = window["transcript_id"]

        if transcript_id not in checked:
            if transcript_id not in transcripts:
                raise ValueError("Original transcript revision is missing")

            source_id, analysis = transcripts[transcript_id]
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError("Source identity is required")

            validate_transcript(analysis)
            expected_id = f"{source_id}:{transcript_digest(analysis)}"
            if transcript_id != expected_id:
                raise ValueError("Original transcript revision changed")

            checked[transcript_id] = analysis

        analysis = checked[transcript_id]

        for row in window["segments"]:
            index = row["segment_index"]
            if type(index) is not int or not 0 <= index < len(analysis.segments):
                raise ValueError("Evidence segment is outside the original transcript")

            original = analysis.segments[index]
            expected = {
                "segment_index": index,
                "start": original.start,
                "end": original.end,
                "text": original.text,
            }
            if row != expected:
                raise ValueError("Evidence differs from the original transcript")

    return checked
