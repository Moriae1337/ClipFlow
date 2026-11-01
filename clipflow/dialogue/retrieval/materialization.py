"""Bind retrieved proposals to original transcript spans and time budgets."""

import math
from typing import Mapping

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.speech import SpeechAnalysis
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


def materialize_retrieved_excerpts(
    request: ModelRequest,
    raw: str,
    transcripts: Mapping[str, tuple[str, SpeechAnalysis]],
) -> list[tuple[RetrievedMomentProposal, DialoguePhraseSpan]]:
    """Resolve proposals against original revisions without certifying meaning.

    :param transcripts: Transcript ID mapped to source ID and original analysis.
    :returns: Proposal/span pairs in model response order.
    """
    selection = validate_retrieved_references(request, raw)

    checked = validate_retrieved_sources(request, transcripts)
    budget = request.storyboard["voice_budget_seconds"]

    policy = DialoguePhrasePolicy()
    result: list[tuple[RetrievedMomentProposal, DialoguePhraseSpan]] = []

    for proposal in selection.moments:
        analysis = checked[proposal.transcript_id]
        indexes = tuple(proposal.segment_indexes)

        if any(not analysis.segments[index].text.strip() for index in indexes):
            raise ValueError("Selected excerpt contains empty speech")

        span = policy._span(analysis, indexes)
        if not 0 <= span.start < span.end <= analysis.duration:
            raise ValueError("Invalid original excerpt interval")
        if span.end - span.start > budget:
            raise ValueError("Original excerpt exceeds the voice budget")

        result.append((proposal, span))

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
    if budget > target:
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
