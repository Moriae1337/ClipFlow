"""Prepared reviews isolate caller evidence and avoid repeated preparation."""

import json

import pytest
from tests.unit.dialogue.test_dialogue_moments import proposal, transcript

from clipflow.dialogue.preparation.moments import PreparedMomentReview, materialize_moments


def test_prepared_review_matches_public_baseline_and_isolates_caller_mutation():
    analysis = transcript()
    prepared = PreparedMomentReview(analysis, "source")
    request = prepared.requests[0]
    raw = json.dumps(dict(status="ready", moments=[proposal()]))
    expected = materialize_moments(analysis, "source", request, raw)
    analysis.segments[0].text = "Changed caller input."
    analysis.segments[0].words[0].start = 99
    assert prepared.materialize(0, request, raw) == expected
    request.storyboard["segments"][0]["text"] = "Changed request."
    with pytest.raises(ValueError, match="does not match"):
        prepared.materialize(0, request, raw)
    assert prepared.materialize(0, prepared.requests[0], raw) == expected


def test_materialization_never_reprepares_the_transcript(monkeypatch):
    from clipflow.dialogue.preparation import moments

    prepared = PreparedMomentReview(transcript(), "source")
    requests = prepared.requests

    def fail(*args, **kwargs):
        raise AssertionError("Preparation must not run per response")

    monkeypatch.setattr(moments, "prepare_moment_requests", fail)
    raw = json.dumps(dict(status="ready", moments=[proposal()]))
    assert len(prepared.materialize(0, requests[0], raw)) == 1


def test_interval_candidates_preserve_baseline_assignments_for_overlaps(monkeypatch):
    import random

    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
    from clipflow.dialogue import speakers

    rng = random.Random(73)
    analysis = SpeechAnalysis(
        file_path="source.mp4",
        duration=200,
        segments=[
            SpeechSegment(
                text=f"Line {i}.",
                start=i * 2,
                end=i * 2 + 1,
                words=[WordTimestamp(word="line", start=i * 2 + 0.1, end=i * 2 + 0.8)],
            )
            for i in range(90)
        ],
    )
    turns = [
        dict(
            start=(start := rng.uniform(0, 180)),
            end=start + rng.uniform(0.01, 19),
            speaker_id=f"voice_{i % 3}",
        )
        for i in range(200)
    ]
    expected_turns = sorted(
        [speakers.SpeakerTurn.model_validate(t) for t in turns], key=lambda t: (t.start, t.end, t.speaker_id)
    )
    original = speakers._interval
    optimized = speakers.attribute_speech(analysis, "source", turns, method="fixture")
    monkeypatch.setattr(speakers, "_interval", lambda start, end, _: original(start, end, expected_turns))
    assert speakers.attribute_speech(analysis, "source", turns, method="fixture") == optimized
