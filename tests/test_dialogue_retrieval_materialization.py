"""Retrieved excerpts retain original revision evidence and padded source clocks."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest
from tests.test_dialogue_context import transcript as transcript
from tests.test_dialogue_fts import database as database
from tests.test_dialogue_retrieval_validation import candidate
from tests.test_dialogue_retrieval_validation import prepared_request as prepared_request

from clipflow.contracts.speech import WordTimestamp
from clipflow.dialogue.retrieval.context import get_context_window
from clipflow.dialogue.retrieval.requests import prepare_retrieval_request
from clipflow.dialogue.storage.store import save_transcript


@pytest.fixture
def originals(prepared_request, transcript):
    _, first, second = prepared_request
    return {first: ("first-source", transcript), second: ("second-source", transcript)}


def materialize(request, moments, originals, *, status="ready"):
    from clipflow.dialogue.retrieval.materialization import materialize_retrieved_excerpts

    return materialize_retrieved_excerpts(
        request, json.dumps(dict(status=status, moments=moments)), originals
    )


def with_budgets(request, **values):
    payload = deepcopy(request.storyboard)
    payload.update(values)
    return replace(request, storyboard=payload)


def from_original(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    request = prepare_retrieval_request(
        [get_context_window(database, transcript_id, 5)],
        "Find a complete thought.",
        target_duration_seconds=20,
        voice_budget_seconds=5,
    )
    return request, transcript_id, {transcript_id: ("source", transcript)}


def test_materialized_excerpt_uses_original_text_and_padded_times(prepared_request, originals):
    request, first, _ = prepared_request
    before_request = deepcopy(request.storyboard)
    before_originals = deepcopy(originals)

    result = materialize(request, [candidate(first)], originals)

    assert len(result) == 1
    proposal, span = result[0]
    assert proposal.transcript_id == first
    assert span.indexes == (5,)
    assert span.text == "Original line 5."
    assert span.start == pytest.approx(9.88)
    assert span.end == pytest.approx(11.18)
    assert span.confidence == 0.5
    assert request.storyboard == before_request
    assert originals == before_originals


def test_each_alternative_has_its_own_budget_and_preserves_response_order(prepared_request, originals):
    request, first, second = prepared_request
    request = with_budgets(request, voice_budget_seconds=1.5)
    result = materialize(request, [candidate(second), candidate(first)], originals)
    assert [proposal.transcript_id for proposal, _ in result] == [second, first]
    assert sum(span.end - span.start for _, span in result) > 1.5
    assert all(span.end - span.start <= 1.5 for _, span in result)


@pytest.mark.parametrize("adjustment", [0, -0.000001])
def test_budget_boundary_includes_padding(prepared_request, originals, adjustment):
    request, first, _ = prepared_request
    request = with_budgets(request, voice_budget_seconds=11.18 - 9.88 + adjustment)
    if adjustment == 0:
        assert len(materialize(request, [candidate(first)], originals)) == 1
    else:
        with pytest.raises(ValueError, match="exceeds the voice budget"):
            materialize(request, [candidate(first)], originals)


def test_raw_segment_duration_fitting_does_not_allow_padding_overflow(prepared_request, originals):
    request, first, _ = prepared_request
    request = with_budgets(request, voice_budget_seconds=1.1)
    with pytest.raises(ValueError, match="exceeds the voice budget"):
        materialize(request, [candidate(first)], originals)


def test_word_times_are_used_when_available(database, transcript):
    transcript.segments[5].words = [
        WordTimestamp(word="Original line 5.", start=10.2, end=10.8, probability=0.9)
    ]
    request, transcript_id, originals = from_original(database, transcript)
    _, span = materialize(request, [candidate(transcript_id)], originals)[0]
    assert span.text == "Original line 5."
    assert span.start == pytest.approx(10.08)
    assert span.end == pytest.approx(10.98)
    assert span.confidence == 0.9


def test_missing_original_revision_is_an_error(prepared_request, originals):
    request, first, second = prepared_request
    del originals[second]
    with pytest.raises(ValueError, match="revision is missing"):
        materialize(request, [candidate(first)], originals)


@pytest.mark.parametrize("change", ["source_id", "text", "word_confidence"])
def test_changed_original_revision_is_rejected(prepared_request, originals, change):
    request, first, _ = prepared_request
    source_id, analysis = originals[first]
    if change == "source_id":
        originals[first] = ("wrong-source", analysis)
    elif change == "text":
        analysis.segments[5].text = "Changed original text."
    else:
        analysis.segments[5].words = [
            WordTimestamp(word="Original line 5.", start=10, end=11, probability=0.8)
        ]
    with pytest.raises(ValueError, match="revision changed"):
        materialize(request, [candidate(first)], originals)


@pytest.mark.parametrize("field,value", [("text", "Modified evidence."), ("start", 0.1), ("end", 2.5)])
def test_modified_evidence_is_rejected_even_outside_the_selected_excerpt(
    prepared_request, originals, field, value
):
    request, first, _ = prepared_request
    payload = deepcopy(request.storyboard)
    payload["evidence"]["windows"][0]["segments"][0][field] = value
    request = replace(request, storyboard=payload)
    with pytest.raises(ValueError, match="differs from the original transcript"):
        materialize(request, [candidate(first)], originals)


@pytest.mark.parametrize("index", [True, -1, 999])
def test_invalid_evidence_indexes_are_rejected(prepared_request, originals, index):
    request, first, _ = prepared_request
    payload = deepcopy(request.storyboard)
    payload["evidence"]["windows"][0]["segments"][0]["segment_index"] = index
    request = replace(request, storyboard=payload)
    with pytest.raises(ValueError, match="outside the original transcript"):
        materialize(request, [candidate(first)], originals)


def test_invalid_original_word_bounds_fail_before_digest_comparison(prepared_request, originals):
    request, first, _ = prepared_request
    originals[first][1].segments[5].words = [WordTimestamp(word="invalid", start=10, end=99)]
    with pytest.raises(ValueError, match="word timestamps"):
        materialize(request, [candidate(first)], originals)


def test_empty_selected_speech_is_rejected(database, transcript):
    transcript.segments[5].text = " "
    request, transcript_id, originals = from_original(database, transcript)
    with pytest.raises(ValueError, match="empty speech"):
        materialize(request, [candidate(transcript_id)], originals)


def test_later_invalid_candidate_raises_instead_of_returning_partial_results(prepared_request, originals):
    request, first, _ = prepared_request
    with pytest.raises(ValueError, match="exceeds the voice budget"):
        materialize(request, [candidate(first), candidate(first, (3, 4, 5, 6))], originals)


def test_insufficient_context_still_checks_original_evidence(prepared_request, originals):
    request, first, _ = prepared_request
    assert materialize(request, [], originals, status="insufficient_context") == []
    originals[first][1].segments[5].text = "Changed original."
    with pytest.raises(ValueError, match="revision changed"):
        materialize(request, [], originals, status="insufficient_context")


@pytest.mark.parametrize("field", ["target_duration_seconds", "voice_budget_seconds"])
@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf"), "5", None])
def test_corrupt_request_budgets_are_rejected(prepared_request, originals, field, value):
    request, first, _ = prepared_request
    request = with_budgets(request, **{field: value})
    with pytest.raises(ValueError, match="finite positive"):
        materialize(request, [candidate(first)], originals)


def test_voice_budget_cannot_exceed_target(prepared_request, originals):
    request, first, _ = prepared_request
    request = with_budgets(request, voice_budget_seconds=21)
    with pytest.raises(ValueError, match="cannot exceed"):
        materialize(request, [candidate(first)], originals)
