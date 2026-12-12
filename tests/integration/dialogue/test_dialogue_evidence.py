"""Prepared context windows merge without losing source identity or relevance order."""

import json
from copy import deepcopy

import pytest
from tests.integration.dialogue.test_dialogue_context import transcript as transcript
from tests.integration.dialogue.test_dialogue_fts import database as database

from clipflow.dialogue.retrieval.context import get_context_window
from clipflow.dialogue.store import save_transcript


def merge(windows):
    from clipflow.dialogue.retrieval.context import merge_context_windows

    return merge_context_windows(windows)


def test_overlapping_windows_preserve_unique_original_segments_and_both_hits(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in (5, 7)]

    result = merge(windows)

    assert len(result) == 1
    assert result[0]["transcript_id"] == transcript_id
    assert result[0]["match_segment_indexes"] == [5, 7]
    assert result[0]["context_segment_indexes"] == [3, 4, 6, 8, 9]
    assert result[0]["segments"] == [
        dict(segment_index=i, text=s.text, start=s.start, end=s.end)
        for i, s in enumerate(transcript.segments)
        if i >= 3
    ]
    assert result[0]["clipped_before"]
    assert not result[0]["clipped_after"]


def test_repeated_window_is_deduplicated(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    window = get_context_window(database, transcript_id, 5)
    assert merge([window, window]) == [window]


@pytest.mark.parametrize("hits", [(8, 1, 5), (5, 8, 1), (1, 5, 8)])
def test_transitive_overlap_merges_whole_chain_in_source_order(database, transcript, hits):
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in hits]
    result = merge(windows)
    assert len(result) == 1
    assert result[0]["match_segment_indexes"] == [1, 5, 8]
    assert [row["segment_index"] for row in result[0]["segments"]] == list(range(10))
    assert not result[0]["clipped_before"] and not result[0]["clipped_after"]


@pytest.mark.parametrize("hits", [(0, 5), (0, 8)])
def test_adjacent_and_disjoint_windows_remain_separate(database, transcript, hits):
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in hits]
    assert merge(windows) == windows


def test_sources_and_revisions_remain_separate_in_original_relevance_order(database, transcript):
    first = save_transcript(database, "a", transcript)
    second = save_transcript(database, "b", transcript)
    revised = transcript.model_copy(deep=True)
    revised.segments[0].text = "Changed revision."
    third = save_transcript(database, "a", revised)
    windows = [get_context_window(database, key, 5) for key in (second, third, first)]
    assert merge(windows) == windows


def test_merged_group_inherits_best_input_priority_not_earliest_source_position(database, transcript):
    first = save_transcript(database, "a", transcript)
    second = save_transcript(database, "b", transcript)
    windows = [
        get_context_window(database, first, 8),
        get_context_window(database, second, 5),
        get_context_window(database, first, 5),
        get_context_window(database, first, 0),
    ]
    result = merge(windows)
    assert [(row["transcript_id"], row["match_segment_indexes"]) for row in result] == [
        (first, [5, 8]),
        (second, [5]),
        (first, [0]),
    ]


@pytest.mark.parametrize("hits", [(0, 1), (1, 0), (7, 9), (9, 7)])
def test_contained_windows_preserve_outer_clipping_flags(database, transcript, hits):
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in hits]
    result = merge(windows)
    assert len(result) == 1
    assert result[0]["match_segment_indexes"] == sorted(hits)
    assert result[0]["clipped_before"] is (min(hits) > 2)
    assert result[0]["clipped_after"] is (max(hits) < 7)


@pytest.mark.parametrize("field,value", [("text", "Conflicting text."), ("start", 999), ("end", 999)])
def test_conflicting_segment_evidence_fails_without_mutating_inputs(database, transcript, field, value):
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in (5, 7)]
    windows[1]["segments"][0][field] = value
    before = deepcopy(windows)
    with pytest.raises(ValueError, match="Conflicting evidence"):
        merge(windows)
    assert windows == before


def test_inputs_and_nested_output_data_are_independent(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in (7, 5, 0)]
    before = deepcopy(windows)
    result = merge(windows)
    assert windows == before
    for window in result:
        window["segments"][0]["text"] = "Changed output."
        window["match_segment_indexes"].append(999)
    assert windows == before


def test_empty_input_has_no_windows():
    assert merge([]) == []


def pack(windows, **kwargs):
    from clipflow.dialogue.retrieval.evidence import build_evidence_pack

    return build_evidence_pack(windows, **kwargs)


def json_size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def test_evidence_pack_merges_before_enforcing_window_limit(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in (5, 7)]
    before = deepcopy(windows)

    result = pack(windows, max_windows=1)

    assert result["status"] == "ready"
    assert result["omitted_windows"] == 0
    assert len(result["windows"]) == 1
    assert result["windows"][0]["match_segment_indexes"] == [5, 7]
    assert len(result["windows"][0]["segments"]) == 7
    assert windows == before


def test_default_pack_limit_preserves_eight_highest_priority_windows(database, transcript):
    ids = [save_transcript(database, f"source-{i}", transcript) for i in range(10)]
    windows = [get_context_window(database, key, 5) for key in reversed(ids)]
    result = pack(windows)
    assert result == {"status": "partial", "windows": windows[:8], "omitted_windows": 2}
    assert json_size(result) <= 48_000


@pytest.mark.parametrize("adjustment,expected_status", [(0, "ready"), (-1, "oversized")])
def test_exact_character_boundary_includes_metadata(database, transcript, adjustment, expected_status):
    transcript_id = save_transcript(database, "source", transcript)
    window = get_context_window(database, transcript_id, 5)
    expected = {"status": "ready", "windows": [window], "omitted_windows": 0}
    budget = json_size(expected) + adjustment

    result = pack([window], max_chars=budget)

    assert result["status"] == expected_status
    assert json_size(result) <= budget
    if adjustment == 0:
        assert result == expected
    else:
        assert result == {"status": "oversized", "windows": [], "omitted_windows": 1}


def test_unicode_and_escaped_text_are_measured_in_serialized_form(database, transcript):
    transcript.segments[5].text = 'Я сказав: "Так!"' + chr(10) + r"C:\відео"
    transcript_id = save_transcript(database, "source", transcript)
    window = get_context_window(database, transcript_id, 5)
    expected = {"status": "ready", "windows": [window], "omitted_windows": 0}
    before = deepcopy(window)
    budget = json_size(expected)

    assert pack([window], max_chars=budget) == expected
    assert pack([window], max_chars=budget - 1)["status"] == "oversized"
    assert json_size(expected) < len(json.dumps(expected, ensure_ascii=True, separators=(",", ":")))
    assert window == before


def test_pack_skips_oversized_window_and_retains_later_complete_window(database, transcript):
    transcript.segments[0].text = "Large original speech. " * 4_000
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in (0, 5)]
    before = deepcopy(windows)

    result = pack(windows)

    assert result == {"status": "partial", "windows": [windows[1]], "omitted_windows": 1}
    assert json_size(result) <= 48_000
    assert windows == before


def test_combined_character_budget_does_not_admit_second_window(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in (0, 5)]
    expected = {"status": "partial", "windows": [windows[0]], "omitted_windows": 1}
    budget = json_size(expected)

    result = pack(windows, max_chars=budget)

    assert result == expected
    assert json_size(result) == budget


def test_empty_pack_has_explicit_status_and_fits_at_exact_metadata_boundary():
    expected = {"status": "empty", "windows": [], "omitted_windows": 0}
    assert pack([]) == expected
    assert pack([], max_chars=json_size(expected)) == expected
    with pytest.raises(ValueError, match="cannot fit evidence metadata"):
        pack([], max_chars=json_size(expected) - 1)


@pytest.mark.parametrize("limit_name", ["max_windows", "max_chars"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 1.0, "8", None])
def test_invalid_pack_limits_are_rejected(limit_name, value):
    with pytest.raises(ValueError, match="positive integer"):
        pack([], **{limit_name: value})


def test_pack_does_not_turn_merge_errors_into_empty_results(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    windows = [get_context_window(database, transcript_id, i) for i in (5, 7)]
    windows[1]["segments"][0]["text"] = "Conflicting speech."
    with pytest.raises(ValueError, match="Conflicting evidence"):
        pack(windows, max_windows=1)


def test_nonfinite_evidence_is_rejected_instead_of_serialized(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    window = get_context_window(database, transcript_id, 5)
    window["segments"][0]["start"] = float("nan")
    with pytest.raises(ValueError, match="Out of range float values"):
        pack([window])
