"""Retrieved dialogue requests expose bounded original evidence and explicit budgets."""

import json
from copy import deepcopy

import pytest
from pydantic import ValidationError
from tests.integration.dialogue.test_dialogue_context import transcript as transcript
from tests.integration.dialogue.test_dialogue_fts import database as database
from tests.unit.dialogue.test_dialogue_moments import proposal

from clipflow.dialogue.retrieval.context import get_context_window
from clipflow.dialogue.store import save_transcript


def prepare(windows, brief="Find a complete thought."):
    from clipflow.dialogue.retrieval.requests import prepare_retrieval_request

    return prepare_retrieval_request(
        windows,
        brief,
        target_duration_seconds=20,
        voice_budget_seconds=5,
    )


def test_request_contains_only_supplied_evidence_and_explicit_budgets(database, transcript):
    from clipflow.dialogue.models import RetrievedMomentSelection
    from clipflow.dialogue.retrieval.prompts import RETRIEVED_MOMENT_PROMPT

    transcript_id = save_transcript(database, "source", transcript)
    window = get_context_window(database, transcript_id, 5)
    before = deepcopy(window)

    request = prepare([window])

    assert request.system_prompt == RETRIEVED_MOMENT_PROMPT
    assert request.response_schema is RetrievedMomentSelection
    assert request.scene_cards == []
    assert request.storyboard == {
        "version": 1,
        "brief": "Find a complete thought.",
        "target_duration_seconds": 20,
        "voice_budget_seconds": 5,
        "evidence": {"status": "ready", "windows": [window], "omitted_windows": 0},
    }
    assert [row["segment_index"] for row in request.storyboard["evidence"]["windows"][0]["segments"]] == [
        3,
        4,
        5,
        6,
        7,
    ]
    encoded = json.dumps(request.storyboard)
    assert "file_path" not in encoded and transcript.file_path not in encoded
    assert "Original line 0." not in encoded
    assert window == before
    window["segments"][0]["text"] = "Changed caller input."
    assert request.storyboard["evidence"]["windows"][0]["segments"][0]["text"] == "Original line 3."


def test_partial_coverage_survives_request_preparation(database, transcript):
    ids = [save_transcript(database, f"source-{i}", transcript) for i in range(9)]
    windows = [get_context_window(database, key, 5) for key in ids]
    request = prepare(windows)
    evidence = request.storyboard["evidence"]
    assert evidence["status"] == "partial" and evidence["omitted_windows"] == 1
    assert len(evidence["windows"]) == 8
    assert len(json.dumps(evidence, ensure_ascii=False, separators=(",", ":"), allow_nan=False)) <= 24_000


def test_empty_evidence_has_no_request():
    assert prepare([]) is None


def test_oversized_evidence_has_no_request_and_is_not_truncated(database, transcript):
    transcript.segments[5].text = "Original speech. " * 3_000
    transcript_id = save_transcript(database, "source", transcript)
    window = get_context_window(database, transcript_id, 5)
    before = deepcopy(window)
    assert prepare([window]) is None
    assert window == before


@pytest.mark.parametrize("brief", [None, 1, "", " ", "x" * 2_001])
def test_invalid_brief_fails_even_with_no_evidence(brief):
    with pytest.raises(ValueError, match="Brief"):
        prepare([], brief)


@pytest.mark.parametrize("field", ["target_duration_seconds", "voice_budget_seconds"])
@pytest.mark.parametrize("value", [True, False, 0, -1, float("nan"), float("inf"), "5", None])
def test_duration_inputs_must_be_finite_positive_numbers(field, value):
    from clipflow.dialogue.retrieval.requests import prepare_retrieval_request

    budgets = dict(target_duration_seconds=20, voice_budget_seconds=5)
    budgets[field] = value
    with pytest.raises(ValueError, match="finite positive"):
        prepare_retrieval_request([], "Find a thought.", **budgets)


def test_voice_budget_cannot_exceed_clip_duration():
    from clipflow.dialogue.retrieval.requests import prepare_retrieval_request

    with pytest.raises(ValueError, match="cannot exceed"):
        prepare_retrieval_request([], "Find a thought.", target_duration_seconds=5, voice_budget_seconds=9)


def test_changed_brief_or_budget_changes_payload_without_mutating_other_requests(database, transcript):
    from clipflow.dialogue.retrieval.requests import prepare_retrieval_request

    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, 5)]
    original = prepare(windows)
    changed_brief = prepare(windows, "Find a different thought.")
    changed_budget = prepare_retrieval_request(
        windows, "Find a complete thought.", target_duration_seconds=20, voice_budget_seconds=3
    )
    assert original.storyboard != changed_brief.storyboard
    assert original.storyboard != changed_budget.storyboard
    assert original.storyboard["voice_budget_seconds"] == 5
    assert original.storyboard["evidence"] == changed_budget.storyboard["evidence"]


def test_new_response_schema_keeps_transcript_ids_distinct():
    from clipflow.dialogue.models import RetrievedMomentSelection

    result = RetrievedMomentSelection.model_validate(
        {
            "status": "ready",
            "moments": [
                dict(proposal((5,)), transcript_id=key) for key in ("speaker-a-revision", "speaker-b-revision")
            ],
        }
    )
    assert [(moment.transcript_id, moment.segment_indexes) for moment in result.moments] == [
        ("speaker-a-revision", [5]),
        ("speaker-b-revision", [5]),
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"transcript_id": ""},
        {"segment_indexes": [True]},
        {"segment_indexes": [1.0]},
        {"text": "Invented replacement dialogue."},
        {"source_start": 12.5},
    ],
)
def test_new_response_schema_rejects_wrong_shapes_and_replacement_speech(change):
    from clipflow.dialogue.models import RetrievedMomentProposal

    value = dict(proposal((5,)), transcript_id="revision")
    value.update(change)
    with pytest.raises(ValidationError):
        RetrievedMomentProposal.model_validate(value)
