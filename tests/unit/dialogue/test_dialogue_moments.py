"""Source-backed moment selection uses model references without rewriting speech."""

import json

import pytest

from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp


def transcript(path="source.mp4"):
    return SpeechAnalysis(
        file_path=str(path),
        duration=12,
        segments=[
            SpeechSegment(
                text="I thought...",
                start=1,
                end=2,
                words=[WordTimestamp(word="I thought", start=1.1, end=1.9)],
            ),
            SpeechSegment(text="I could not", start=2.3, end=3.4),
            SpeechSegment(text="fight again.", start=3.4, end=4.5),
            SpeechSegment(text="But now I have a reason.", start=6, end=8),
        ],
    )


def proposal(indexes=(0, 1, 2), **extra):
    return dict(
        segment_indexes=list(indexes),
        meaning="A complete admission",
        context_status="standalone",
        context_segment_indexes=[],
        context_explanation="The words explain the thought.",
        **extra,
    )


def resolve(raw, analysis=None, window=None, max_duration=20):
    from clipflow.dialogue.preparation.moments import materialize_moments, prepare_moment_requests

    analysis = analysis or transcript()
    window = window or prepare_moment_requests(analysis, "source", max_duration=max_duration)[0]
    return materialize_moments(analysis, "source", window, json.dumps(raw), max_duration=max_duration)


def test_model_can_select_three_segments_with_open_boundary_and_original_pauses():
    rows = resolve(dict(status="ready", moments=[proposal()]))
    moment = rows[0]
    assert moment.option.text == "I thought... I could not fight again."
    assert moment.option.segment_indexes == (0, 1, 2)
    assert moment.option.source_start == pytest.approx(0.98)
    assert moment.option.source_end == pytest.approx(4.68)
    assert moment.option.context_after == "But now I have a reason."
    assert moment.context_status == "standalone"


@pytest.mark.parametrize("indexes", [(0, 2), (2, 1), (1, 1), (9,)])
def test_invalid_or_noncontiguous_source_references_fail(indexes):
    with pytest.raises(ValueError, match="segment|reference|contiguous"):
        resolve(dict(status="ready", moments=[proposal(indexes)]))


def test_model_cannot_rewrite_speech_or_return_an_empty_ready_selection():
    with pytest.raises(ValueError):
        resolve(dict(status="ready", moments=[proposal(text="Invented speech")]))
    with pytest.raises(ValueError, match="status|moments"):
        resolve(dict(status="ready", moments=[]))
    assert resolve(dict(status="insufficient_context", moments=[])) == []


def test_missing_context_is_retained_and_never_promoted_to_standalone():
    choice = proposal((3,))
    choice.update(
        context_status="requires_context",
        context_segment_indexes=[0, 1, 2],
        context_explanation="The reason follows the earlier admission.",
    )
    moment = resolve(dict(status="ready", moments=[choice]))[0]
    assert moment.context_status == "requires_context"
    assert moment.context_segment_indexes == (0, 1, 2)
    choice["context_segment_indexes"] = [99]
    with pytest.raises(ValueError, match="context"):
        resolve(dict(status="ready", moments=[choice]))


def test_overlong_moment_is_rejected_without_trimming():
    with pytest.raises(ValueError, match="duration"):
        resolve(dict(status="ready", moments=[proposal()]), max_duration=2)


def test_windows_cover_source_and_allow_a_moment_across_core_boundary():
    from clipflow.dialogue.preparation.moments import prepare_moment_requests

    analysis = SpeechAnalysis(
        file_path="source.mp4",
        duration=70,
        segments=[SpeechSegment(text=f"Line {i}.", start=i * 2, end=i * 2 + 1) for i in range(30)],
    )
    requests = prepare_moment_requests(analysis, "source")
    cores = [i for r in requests for i in r.storyboard["start_segment_indexes"]]
    assert cores == list(range(30))
    first = requests[0]
    assert 20 in {s["segment_index"] for s in first.storyboard["segments"]}
    rows = resolve(dict(status="ready", moments=[proposal((18, 19, 20))]), analysis, first)
    assert rows[0].option.segment_indexes == (18, 19, 20)
    assert not first.scene_cards


@pytest.mark.parametrize("bad", [float("nan"), -1, 99])
def test_corrupt_transcript_times_fail_before_model_request(bad):
    from clipflow.dialogue.preparation.moments import prepare_moment_requests

    analysis = transcript()
    analysis.segments[0].start = bad
    with pytest.raises(ValueError, match="timestamp|time|bounds"):
        prepare_moment_requests(analysis, "source")


@pytest.mark.parametrize("index", [True, 1.0, "1"])
def test_segment_references_must_be_json_integers(index):
    with pytest.raises(ValueError):
        resolve(dict(status="ready", moments=[proposal((index,))]))


def test_large_segments_still_produce_bounded_windows():
    from clipflow.dialogue.preparation.moments import prepare_moment_requests

    analysis = SpeechAnalysis(
        file_path="source.mp4",
        duration=20,
        segments=[SpeechSegment(text="a" * 6000, start=i * 2, end=i * 2 + 1) for i in range(6)],
    )
    for request in prepare_moment_requests(analysis, "source"):
        assert sum(len(row["text"]) for row in request.storyboard["segments"]) <= 12000


def test_split_negation_and_overlapping_alternatives_keep_source_words_and_ids():
    analysis = transcript()
    analysis.segments[1].text = "I could"
    analysis.segments[2].text = "not fight again."
    moments = resolve(dict(status="ready", moments=[proposal(), proposal((1, 2))]), analysis)
    assert moments[0].option.text == "I thought... I could not fight again."
    assert moments[1].option.text == "I could not fight again."
    assert moments[0].option.cue_id != moments[1].option.cue_id


def test_nested_segment_or_word_clocks_cannot_truncate_selected_speech():
    from clipflow.dialogue.preparation.moments import prepare_moment_requests

    analysis = transcript()
    analysis.segments[1].end = 7
    with pytest.raises(ValueError, match="timestamp"):
        prepare_moment_requests(analysis, "source")
    analysis = transcript()
    analysis.segments[0].words.append(WordTimestamp(word="overlap", start=1.2, end=1.3))
    with pytest.raises(ValueError, match="timestamp"):
        prepare_moment_requests(analysis, "source")


def test_moment_selection_supports_validated_word_subunits_without_splitting_negation():
    from clipflow.dialogue.preparation.moments import materialize_moments, prepare_moment_requests
    from clipflow.dialogue.preparation.prompts import MOMENT_PROMPT

    plain = transcript()
    assert prepare_moment_requests(plain, "source")[0].system_prompt == MOMENT_PROMPT
    assert "segment_subunits" not in prepare_moment_requests(plain, "source")[0].storyboard

    analysis = SpeechAnalysis(
        file_path="source.mp4",
        duration=12.0,
        segments=[
            SpeechSegment(
                text="Wait. I didn't cut you.",
                start=1.0,
                end=5.0,
                words=[
                    WordTimestamp(word="Wait.", start=1.1, end=1.5, probability=0.8),
                    WordTimestamp(word="I", start=2.0, end=2.2, probability=0.9),
                    WordTimestamp(word="didn't", start=2.2, end=2.6, probability=0.95),
                    WordTimestamp(word="cut", start=2.6, end=2.9, probability=0.9),
                    WordTimestamp(word="you.", start=2.9, end=3.4, probability=0.9),
                ],
            ),
            SpeechSegment(text="Stay back.", start=6.0, end=7.0),
        ],
    )
    request = prepare_moment_requests(analysis, "source", max_duration=2.0)[0]
    assert request.storyboard["segment_subunits"] == [
        {
            "segment_index": 0,
            "units": [
                {"word_range": [0, 1], "text": "Wait.", "start": 0.98, "end": 1.68},
                {"word_range": [1, 5], "text": "I didn't cut you.", "start": 1.88, "end": 3.58},
            ],
        }
    ]
    first_choice = proposal((0,), word_range=[0, 1])
    first_choice["meaning"] = "A warning"
    second_choice = proposal((0,), word_range=[1, 5])
    second_choice["meaning"] = "Negation preserved"
    raw = json.dumps(dict(status="ready", moments=[first_choice, second_choice]))
    moments = materialize_moments(analysis, "source", request, raw, max_duration=2.0)
    assert [m.option.text for m in moments] == ["Wait.", "I didn't cut you."]
    assert moments[0].option.cue_id != moments[1].option.cue_id

    for bad_proposal in (
        proposal((0,), word_range=[2, 5]),
        proposal((0, 1), word_range=[0, 1]),
    ):
        with pytest.raises(ValueError, match="word range"):
            materialize_moments(
                analysis,
                "source",
                request,
                json.dumps(dict(status="ready", moments=[bad_proposal])),
                max_duration=2.0,
            )
