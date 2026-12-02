"""Prepare bounded semantic requests and bind proposed moments to original speech."""

import math
from copy import deepcopy
from dataclasses import replace
from typing import Any, Optional

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.models import DialogueMoment, DialogueMomentSelection, DialogueOption
from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy, segment_word_subunits
from clipflow.dialogue.preparation.prompts import MOMENT_PROMPT, SUBUNIT_MOMENT_PROMPT
from clipflow.dialogue.preparation.validation import validate_transcript

MOMENT_VERSION = 1


class MomentTooLong(ValueError):
    """A proposed moment runs past ``max_duration``; the message tells the model how to split it."""


def _validate_analysis(analysis: SpeechAnalysis, max_duration: float) -> None:
    """Validate moment policy before checking transcript clocks."""
    if not math.isfinite(max_duration) or max_duration <= 0:
        raise ValueError("Moment duration must be finite and positive")
    validate_transcript(analysis)


def prepare_moment_requests(
    analysis: SpeechAnalysis,
    source_id: str,
    *,
    max_duration: float = 20,
    speaker_attribution: Optional[dict] = None,
) -> list[ModelRequest]:
    """Cover transcript starts with bounded windows and overlapping following context.

    :returns: Requests in source order, with global segment indexes and no local paths.
    :raises ValueError: Corrupt clocks or a segment exceeding the text budget.
    """
    _validate_analysis(analysis, max_duration)
    if speaker_attribution is not None:
        from clipflow.dialogue.speakers import validate_attribution

        validated_attribution = validate_attribution(speaker_attribution, analysis, source_id)
    rows: list[dict[str, Any]] = [
        dict(segment_index=i, text=s.text, start=s.start, end=s.end) for i, s in enumerate(analysis.segments)
    ]
    if not source_id or any(len(s.text) > 6000 for s in analysis.segments):
        raise ValueError("Source identity is required; transcript segment exceeds text budget")
    requests = []
    start = 0
    while start < len(rows):
        stop, size = start, 0
        while stop < len(rows) and stop - start < 20 and size + len(rows[stop]["text"]) <= 6000:
            size += len(rows[stop]["text"])
            stop += 1
        left, right = max(0, start - 2), stop
        size = sum(len(r["text"]) for r in rows[left:right])
        while size > 12000 and left < start:
            size -= len(rows[left]["text"])
            left += 1
        while (
            right < len(rows)
            and right - left < 40
            and rows[right]["start"] - rows[stop - 1]["end"] <= max_duration
            and size + len(rows[right]["text"]) <= 12000
        ):
            size += len(rows[right]["text"])
            right += 1
        storyboard: dict[str, Any] = dict(
            version=MOMENT_VERSION,
            source_id=source_id,
            language=analysis.language,
            max_duration_seconds=max_duration,
            start_segment_indexes=list(range(start, stop)),
            segments=rows[left:right],
            context_clipped_before=left > 0,
            context_clipped_after=right < len(rows),
        )
        prompt = MOMENT_PROMPT
        subunits = [
            {"segment_index": row["segment_index"], "units": units}
            for row in rows[left:right]
            for units in (segment_word_subunits(analysis, row["segment_index"], max_duration=max_duration),)
            if units
        ]
        if subunits:
            storyboard["segment_subunits"] = subunits
            prompt += SUBUNIT_MOMENT_PROMPT
        requests.append(ModelRequest(prompt, storyboard, [], DialogueMomentSelection))
        start = stop
    if speaker_attribution is not None:
        from clipflow.dialogue.speakers import SPEAKER_CONTEXT_PROMPT, _context_from_validated

        enriched = []
        for request in requests:
            attribution_context = _context_from_validated(
                analysis, validated_attribution, [r["segment_index"] for r in request.storyboard["segments"]]
            )
            enriched.append(
                replace(
                    request,
                    system_prompt=request.system_prompt + SPEAKER_CONTEXT_PROMPT,
                    storyboard=dict(request.storyboard, speaker_attribution=attribution_context),
                )
            )
        requests = enriched
    return requests


def materialize_moments(
    analysis: SpeechAnalysis,
    source_id: str,
    request: ModelRequest,
    raw: str,
    *,
    max_duration: float = 20,
    speaker_attribution: Optional[dict] = None,
) -> list[DialogueMoment]:
    """Resolve model references into exact original excerpts without semantic certification."""
    _validate_analysis(analysis, max_duration)
    expected = prepare_moment_requests(
        analysis, source_id, max_duration=max_duration, speaker_attribution=speaker_attribution
    )
    if not any(
        r.storyboard == request.storyboard and r.system_prompt == request.system_prompt for r in expected
    ):
        raise ValueError("Moment request does not match source transcript")
    return _materialize_validated_moments(analysis, source_id, request, raw, max_duration)


def _materialize_validated_moments(
    analysis: SpeechAnalysis,
    source_id: str,
    request: ModelRequest,
    raw: str,
    max_duration: float,
    *,
    drop_long: bool = False,
) -> list[DialogueMoment]:
    """Bind proposals using source evidence owned by a prepared review.

    :param drop_long: Leave out moments over ``max_duration`` instead of raising.
    """
    selection = DialogueMomentSelection.model_validate_json(raw)
    if (selection.status == "ready") != bool(selection.moments):
        raise ValueError("Selection status and moments disagree")
    if not selection.moments:
        return []
    supplied = {row["segment_index"] for row in request.storyboard["segments"]}
    starts = set(request.storyboard["start_segment_indexes"])
    allowed_subunits = {
        item["segment_index"]: {(unit["word_range"][0], unit["word_range"][1]) for unit in item["units"]}
        for item in request.storyboard.get("segment_subunits", ())
    }
    transcript = tuple(
        dict(segment_index=i, text=s.text, start=s.start, end=s.end) for i, s in enumerate(analysis.segments)
    )
    policy = DialoguePhrasePolicy()
    result, seen = [], set()
    for proposal in selection.moments:
        indexes = proposal.segment_indexes
        if (
            any(type(i) is not int for i in indexes)
            or not set(indexes) <= supplied
            or indexes[0] not in starts
            or indexes != list(range(indexes[0], indexes[-1] + 1))
        ):
            raise ValueError("Moment segment references must be supplied and contiguous")
        word_range = (
            (proposal.word_range[0], proposal.word_range[1]) if proposal.word_range is not None else None
        )
        if word_range is not None and (
            len(indexes) != 1 or word_range not in allowed_subunits.get(indexes[0], ())
        ):
            raise ValueError("Selected word range was not supplied")
        context = proposal.context_segment_indexes
        if (
            any(type(i) is not int for i in context)
            or len(set(context)) != len(context)
            or not set(context) <= supplied
            or set(context) & set(indexes)
            or (proposal.context_status == "requires_context" and not context)
            or (proposal.context_status == "standalone" and context)
        ):
            raise ValueError("Invalid moment context references")
        key = tuple(indexes)
        seen_key = (key, word_range)
        if seen_key in seen or any(not analysis.segments[i].text.strip() for i in indexes):
            raise ValueError("Duplicate or empty moment segment selection")
        seen.add(seen_key)
        span = policy.span_for(analysis, key, word_range=word_range)
        if span.end <= span.start:
            raise ValueError("Moment duration exceeds the allowed source interval")
        if span.end - span.start > max_duration:
            if drop_long:
                continue
            raise MomentTooLong(
                f"Moment {indexes[0]}-{indexes[-1]} runs {span.end - span.start:.1f} s, over "
                f"max_duration_seconds {max_duration:g}; split it into shorter moments where a thought ends."
            )
        cue_suffix = f"_w{word_range[0]}_{word_range[1]}" if word_range is not None else ""
        option = DialogueOption(
            cue_id=f"moment_v{MOMENT_VERSION}_{source_id[:16]}_{indexes[0]}_{indexes[-1]}{cue_suffix}",
            source_id=source_id,
            text=span.text,
            source_start=span.start,
            source_end=span.end,
            source_video_path=analysis.file_path,
            source_duration=analysis.duration,
            confidence=span.confidence,
            context_before=analysis.segments[indexes[0] - 1].text if indexes[0] else "",
            context_after=analysis.segments[indexes[-1] + 1].text
            if indexes[-1] + 1 < len(analysis.segments)
            else "",
            source_segments=transcript,
            segment_indexes=key,
        )
        result.append(
            DialogueMoment(
                option,
                proposal.meaning,
                proposal.context_status,
                tuple(context),
                proposal.context_explanation,
            )
        )
    return result


class PreparedMomentReview:
    """Own isolated source evidence and prepare each review window once."""

    def __init__(
        self,
        analysis: SpeechAnalysis,
        source_id: str,
        *,
        max_duration: float = 20,
        speaker_attribution: Optional[dict] = None,
    ) -> None:
        self._analysis = analysis.model_copy(deep=True)
        self._source_id = source_id
        self._max_duration = max_duration
        self._requests = prepare_moment_requests(
            self._analysis,
            source_id,
            max_duration=max_duration,
            speaker_attribution=deepcopy(speaker_attribution),
        )

    @property
    def requests(self) -> list[ModelRequest]:
        """Return request copies without exposing owned review evidence."""
        return deepcopy(self._requests)

    def materialize(
        self, index: int, request: ModelRequest, raw: str, *, drop_long: bool = False
    ) -> list[DialogueMoment]:
        """Reject altered requests and bind against the internally owned transcript."""
        if type(index) is not int or not 0 <= index < len(self._requests):
            raise ValueError("Unknown prepared moment window")
        expected = self._requests[index]
        if request.storyboard != expected.storyboard or request.system_prompt != expected.system_prompt:
            raise ValueError("Moment request does not match source transcript")
        return _materialize_validated_moments(
            self._analysis,
            self._source_id,
            expected,
            raw,
            self._max_duration,
            drop_long=drop_long,
        )
