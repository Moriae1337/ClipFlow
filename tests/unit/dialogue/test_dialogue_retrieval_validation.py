"""Retrieved proposals may reference only their supplied transcript evidence."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest
from pydantic import ValidationError
from tests.integration.dialogue.test_dialogue_context import transcript as transcript
from tests.integration.dialogue.test_dialogue_fts import database as database
from tests.unit.dialogue.test_dialogue_moments import proposal

from clipflow.dialogue.models import DialogueMomentSelection
from clipflow.dialogue.retrieval.context import get_context_window
from clipflow.dialogue.retrieval.requests import prepare_retrieval_request
from clipflow.dialogue.store import save_transcript


@pytest.fixture
def prepared_request(database, transcript):
    first = save_transcript(database, "first-source", transcript)
    second = save_transcript(database, "second-source", transcript)
    windows = [
        get_context_window(database, first, 0),
        get_context_window(database, first, 5),
        get_context_window(database, second, 5),
    ]
    request = prepare_retrieval_request(
        windows, "Find a complete thought.", target_duration_seconds=20, voice_budget_seconds=5
    )
    return request, first, second


def candidate(transcript_id, indexes=(5,), **changes):
    value = dict(proposal(indexes), transcript_id=transcript_id)
    value.update(changes)
    return value


def validate(request, moments, *, status="ready"):
    from clipflow.dialogue.retrieval.validation import validate_retrieved_references

    raw = json.dumps(dict(status=status, moments=moments))
    return validate_retrieved_references(request, raw)


def test_valid_contiguous_excerpt_returns_parsed_proposal_without_mutating_request(prepared_request):
    request, first, _ = prepared_request
    before = deepcopy(request.storyboard)
    result = validate(request, [candidate(first, (4, 5, 6))])
    assert result.status == "ready" and len(result.moments) == 1
    assert result.moments[0].transcript_id == first
    assert result.moments[0].segment_indexes == [4, 5, 6]
    assert request.storyboard == before


def test_same_segment_index_in_different_transcripts_is_not_a_duplicate(prepared_request):
    request, first, second = prepared_request
    result = validate(request, [candidate(first), candidate(second)])
    assert [p.transcript_id for p in result.moments] == [first, second]


@pytest.mark.parametrize("indexes", [(4, 6), (6, 5), (5, 5)])
def test_noncontiguous_reversed_and_repeated_indexes_fail(prepared_request, indexes):
    request, first, _ = prepared_request
    with pytest.raises(ValueError, match="contiguous"):
        validate(request, [candidate(first, indexes)])


def test_contiguous_excerpt_cannot_bridge_two_separate_supplied_windows(prepared_request):
    request, first, _ = prepared_request
    with pytest.raises(ValueError, match="one supplied window"):
        validate(request, [candidate(first, (2, 3))])


@pytest.mark.parametrize("indexes", [(8,), (999,), (-1,)])
def test_unseen_indexes_are_rejected_even_if_they_might_exist_in_original_source(prepared_request, indexes):
    request, first, _ = prepared_request
    with pytest.raises(ValueError, match="supplied window"):
        validate(request, [candidate(first, indexes)])


def test_unsupplied_transcript_revision_is_rejected(prepared_request):
    request, _, _ = prepared_request
    with pytest.raises(ValueError, match="transcript was not supplied"):
        validate(request, [candidate("different-revision")])


@pytest.mark.parametrize("context_index", [0, 4])
def test_context_may_reference_supplied_evidence_elsewhere_in_same_transcript(
    prepared_request, context_index
):
    request, first, _ = prepared_request
    result = validate(
        request,
        [candidate(first, context_status="requires_context", context_segment_indexes=[context_index])],
    )
    assert result.moments[0].context_segment_indexes == [context_index]


def test_context_available_only_in_another_transcript_is_rejected(prepared_request):
    request, _, second = prepared_request
    with pytest.raises(ValueError, match="context references"):
        validate(request, [candidate(second, context_status="requires_context", context_segment_indexes=[0])])


@pytest.mark.parametrize(
    "status,context",
    [
        ("requires_context", []),
        ("requires_context", [4, 4]),
        ("requires_context", [5]),
        ("requires_context", [999]),
    ],
)
def test_inconsistent_or_invalid_context_is_rejected(prepared_request, status, context):
    request, first, _ = prepared_request
    with pytest.raises(ValueError, match="context references"):
        validate(request, [candidate(first, context_status=status, context_segment_indexes=context)])


def test_a_standalone_moment_drops_its_stray_context(prepared_request):
    request, first, _ = prepared_request
    result = validate(request, [candidate(first, context_status="standalone", context_segment_indexes=[4])])
    assert result.moments[0].context_status == "standalone"
    assert result.moments[0].context_segment_indexes == []


def test_uncertain_context_can_have_no_resolved_references(prepared_request):
    request, first, _ = prepared_request
    result = validate(request, [candidate(first, context_status="uncertain")])
    assert result.moments[0].context_status == "uncertain"


def test_duplicate_excerpt_is_rejected_even_with_different_meaning(prepared_request):
    request, first, _ = prepared_request
    with pytest.raises(ValueError, match="Duplicate retrieved excerpt"):
        validate(request, [candidate(first), candidate(first, meaning="A different explanation")])


def test_insufficient_context_requires_no_candidates(prepared_request):
    request, first, _ = prepared_request
    assert validate(request, [], status="insufficient_context").moments == []
    with pytest.raises(ValueError, match="status and moments disagree"):
        validate(request, [candidate(first)], status="insufficient_context")
    with pytest.raises(ValueError, match="status and moments disagree"):
        validate(request, [])


@pytest.mark.parametrize("changed", ["prompt", "schema", "version"])
def test_wrong_request_recipe_is_rejected(prepared_request, changed):
    request, first, _ = prepared_request
    if changed == "prompt":
        request = replace(request, system_prompt="Different prompt")
    elif changed == "schema":
        request = replace(request, response_schema=DialogueMomentSelection)
    else:
        payload = deepcopy(request.storyboard)
        payload["version"] = 99
        request = replace(request, storyboard=payload)
    with pytest.raises(ValueError, match="request recipe"):
        validate(request, [candidate(first)])


def test_empty_request_evidence_is_not_a_valid_insufficient_context_response(prepared_request):
    request, _, _ = prepared_request
    payload = deepcopy(request.storyboard)
    payload["evidence"]["windows"] = []
    request = replace(request, storyboard=payload)
    with pytest.raises(ValueError, match="contains no evidence"):
        validate(request, [], status="insufficient_context")


@pytest.mark.parametrize("raw", ["not json", "{}", '{"status":"ready","moments":[{"text":"invented"}]}'])
def test_malformed_responses_propagate_schema_errors(prepared_request, raw):
    from clipflow.dialogue.retrieval.validation import validate_retrieved_references

    request, _, _ = prepared_request
    with pytest.raises(ValidationError):
        validate_retrieved_references(request, raw)


def test_word_range_requires_matching_supplied_subunit_and_allows_distinct_subunits(prepared_request):
    request, first, _ = prepared_request
    with pytest.raises(ValueError, match="word range"):
        validate(request, [candidate(first, (5,), word_range=[0, 1])])

    payload = deepcopy(request.storyboard)
    payload["segment_subunits"] = [
        {
            "transcript_id": first,
            "segment_index": 5,
            "units": [
                {"word_range": [0, 1], "text": "Part 1.", "start": 9.88, "end": 10.3},
                {"word_range": [1, 3], "text": "Part 2.", "start": 10.3, "end": 11.18},
            ],
        }
    ]
    from clipflow.dialogue.retrieval.prompts import RETRIEVED_MOMENT_PROMPT, SUBUNIT_RETRIEVAL_PROMPT

    with_subunits = replace(
        request,
        system_prompt=RETRIEVED_MOMENT_PROMPT + SUBUNIT_RETRIEVAL_PROMPT,
        storyboard=payload,
    )
    res = validate(
        with_subunits,
        [candidate(first, (5,), word_range=[0, 1]), candidate(first, (5,), word_range=[1, 3])],
    )
    assert [m.word_range for m in res.moments] == [[0, 1], [1, 3]]
    with pytest.raises(ValueError, match="Duplicate retrieved excerpt"):
        validate(
            with_subunits,
            [candidate(first, (5,), word_range=[0, 1]), candidate(first, (5,), word_range=[0, 1])],
        )
    with pytest.raises(ValueError, match="word range"):
        validate(with_subunits, [candidate(first, (5,), word_range=[0, 2])])


def _mixed_attribution(analysis, source_id):
    from clipflow.dialogue.speakers import attribute_speech

    # The voice changes inside segment 5 ([10, 11] s): one mixed segment, others assigned.
    turns = [
        dict(start=0.0, end=10.5, speaker_id="voice_00"),
        dict(start=10.5, end=analysis.duration, speaker_id="voice_01"),
    ]
    return attribute_speech(analysis, source_id, turns, method="fixture")


def test_retrieval_request_adds_compact_speaker_evidence_only_when_supplied(database, transcript):
    from clipflow.dialogue.speakers import SPEAKER_CONTEXT_PROMPT

    tid = save_transcript(database, "first-source", transcript)
    windows = [get_context_window(database, tid, 5)]
    args = dict(target_duration_seconds=20, voice_budget_seconds=5)
    originals = {tid: ("first-source", transcript)}
    plain = prepare_retrieval_request(windows, "Find a thought.", transcripts=originals, **args)
    voiced = prepare_retrieval_request(
        windows,
        "Find a thought.",
        transcripts=originals,
        speaker_attributions={tid: _mixed_attribution(transcript, "first-source")},
        **args,
    )

    assert "speaker_attribution" not in plain.storyboard
    assert SPEAKER_CONTEXT_PROMPT not in plain.system_prompt
    assert voiced.system_prompt == plain.system_prompt + SPEAKER_CONTEXT_PROMPT
    (context,) = voiced.storyboard["speaker_attribution"]
    assert context["transcript_id"] == tid
    rows = {row["segment_index"]: row for row in context["segments"]}
    assert sorted(rows) == [s["segment_index"] for s in windows[0]["segments"]]
    assert rows[5]["status"] == "mixed" and "words" in rows[5]
    assert rows[4] == dict(segment_index=4, speaker_ids=["voice_00"], status="assigned", coverage=1.0)
    assert {k: v for k, v in voiced.storyboard.items() if k != "speaker_attribution"} == plain.storyboard


def test_oversized_speaker_evidence_is_omitted_explicitly(database, transcript, monkeypatch):
    from clipflow.dialogue.retrieval import requests

    tid = save_transcript(database, "first-source", transcript)
    windows = [get_context_window(database, tid, 5)]
    monkeypatch.setattr(requests, "MAX_RETRIEVAL_PAYLOAD_CHARS", 10)
    request = prepare_retrieval_request(
        windows,
        "Find a thought.",
        target_duration_seconds=20,
        voice_budget_seconds=5,
        transcripts={tid: ("first-source", transcript)},
        speaker_attributions={tid: _mixed_attribution(transcript, "first-source")},
    )

    assert request.storyboard["evidence"]["status"] == "ready"
    (context,) = request.storyboard["speaker_attribution"]
    assert context["segments"] == []
    assert context["omitted_segments"] == len(windows[0]["segments"])



def test_an_id_cut_at_its_colon_takes_the_only_supplied_id_starting_so(database, transcript):
    # Live 5b4c: Gemma 4 E4B returned only the part before ':'.
    first = save_transcript(database, "first-source", transcript)
    request = prepare_retrieval_request(
        [get_context_window(database, first, 5)], "Find a complete thought.",
        target_duration_seconds=20, voice_budget_seconds=5,
    )
    assert ":" in first
    result = validate(request, [candidate(first.split(":")[0])])
    assert result.moments[0].transcript_id == first


def test_an_id_shared_by_two_supplied_transcripts_names_them_in_the_error(database, transcript):
    ids = [save_transcript(database, source, transcript) for source in ("source-a", "source-b")]
    request = prepare_retrieval_request(
        [get_context_window(database, t, 5) for t in ids], "Find a complete thought.",
        target_duration_seconds=20, voice_budget_seconds=5,
    )
    with pytest.raises(ValueError, match=f"not supplied; use one of: {ids[0]}, {ids[1]}"):
        validate(request, [candidate("source-")])
