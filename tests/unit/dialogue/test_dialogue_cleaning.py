"""Unreliable ASR segments are hidden from the model, never removed from the stored transcript."""

from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
from clipflow.dialogue.retrieval.cleaning import unreliable_segments, without_unreliable


def segment(text, words):
    return SpeechSegment(
        text=text,
        start=words[0][1],
        end=words[-1][2],
        words=[WordTimestamp(word=w, start=s, end=e, probability=p) for w, s, e, p in words],
    )


def test_each_rule_names_its_reason_and_clean_lines_stay():
    analysis = SpeechAnalysis(
        file_path="s.mp4",
        duration=60,
        segments=[
            segment("お前は強い", [("お前は", 0.0, 0.5, 0.9), ("強い", 0.5, 1.0, 0.95)]),
            segment("え investment", [("え", 2.0, 2.2, 0.3), ("investment", 2.2, 2.8, 0.2)]),
            segment("大人の仇", [("大", 10.0, 10.6, 0.9), ("人の仇", 20.0, 21.0, 0.9)]),
            segment("おりゆうおりゆうおりゆう", [("おりゆうおりゆうおりゆう", 30.0, 33.0, 0.8)]),
        ],
    )
    assert unreliable_segments(analysis) == {
        1: "low_confidence",
        2: "broken_timing",
        3: "repetition_loop",
    }


def test_window_loses_hidden_context_but_a_hidden_hit_drops_the_window():
    window = dict(
        transcript_id="t",
        match_segment_indexes=[1],
        context_segment_indexes=[0, 2],
        segments=[dict(segment_index=i, start=i, end=i + 0.5, text=f"l{i}") for i in range(3)],
    )
    cleaned = without_unreliable(window, {2})
    assert cleaned["context_segment_indexes"] == [0]
    assert [s["segment_index"] for s in cleaned["segments"]] == [0, 1]
    assert window["context_segment_indexes"] == [0, 2]
    assert without_unreliable(window, {1}) is None


def test_conversations_open_at_the_longest_pauses_of_this_transcript():
    from clipflow.dialogue.retrieval.conversations import conversation_starts

    # Ten lines 0.3 s apart, then two long pauses: only those open conversations.
    times = [i * 1.0 for i in range(10)] + [20.0, 21.0, 40.0]
    analysis = SpeechAnalysis(
        file_path="s.mp4",
        duration=60,
        segments=[segment(f"l{i}", [(f"l{i}", t, t + 0.7, 0.9)]) for i, t in enumerate(times)],
    )
    assert conversation_starts(analysis, set()) == [0, 10, 12]
    # A hidden line is skipped: the pause is measured between the visible neighbours.
    assert conversation_starts(analysis, {10}) == [0, 11, 12]


def test_short_pauses_never_split_even_when_they_are_the_longest():
    from clipflow.dialogue.retrieval.conversations import conversation_starts

    analysis = SpeechAnalysis(
        file_path="s.mp4",
        duration=10,
        segments=[segment(f"l{i}", [(f"l{i}", i * 1.0, i * 1.0 + 0.5, 0.9)]) for i in range(6)],
    )
    assert conversation_starts(analysis, set()) == [0]


def test_map_summaries_must_cover_every_conversation_and_picks_must_exist():
    import json

    import pytest

    from clipflow.dialogue.retrieval.conversation_map import (
        prepare_map_requests,
        validate_pick,
        validate_summaries,
    )

    analysis = SpeechAnalysis(
        file_path="s.mp4",
        duration=60,
        segments=[segment(f"l{i}", [(f"l{i}", t, t + 0.5, 0.9)]) for i, t in enumerate([0.0, 1.0, 20.0, 21.0])],
    )
    (request,) = prepare_map_requests(analysis, set(), [0, 2])
    assert [r["lines"] for r in request.storyboard["conversations"]] == [["l0", "l1"], ["l2", "l3"]]
    ok = json.dumps(dict(summaries=[dict(conversation=0, summary="a"), dict(conversation=2, summary="b")]))
    assert validate_summaries(ok, request) == {0: "a", 2: "b"}
    with pytest.raises(ValueError, match="every supplied conversation"):
        validate_summaries(json.dumps(dict(summaries=[dict(conversation=0, summary="a")])), request)

    maps = [dict(transcript_id="t", conversations=[dict(conversation=0), dict(conversation=2)])]
    pick = lambda c: json.dumps(dict(status="ready", explanation="x", picks=[dict(transcript_id="t", conversation=c, reason="r")] * 2))
    assert [p.conversation for p in validate_pick(pick(2), maps).picks] == [2]
    with pytest.raises(ValueError, match="supplied"):
        validate_pick(pick(1), maps)
