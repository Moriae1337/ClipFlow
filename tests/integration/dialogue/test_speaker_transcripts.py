"""Speaker attribution preserves source words and separates names from voice evidence."""

import copy
import json
from pathlib import Path

import pytest

from clipflow.contracts.speech import SpeechAnalysis


def speech():
    return SpeechAnalysis.model_validate(dict(
        file_path="source.mp4", language="en", duration=4,
        segments=[
            dict(text="Hello there", start=0, end=2, words=[
                dict(word="Hello", start=0, end=1), dict(word="there", start=1, end=2),
            ]),
            dict(text="My name is Sam", start=2, end=4, words=[]),
        ],
    ))


def turns():
    return [dict(start=0, end=1, speaker_id="voice_00"),
            dict(start=1, end=4, speaker_id="voice_01")]


def attribution(analysis=None, intervals=None):
    from clipflow.dialogue.speakers import attribute_speech
    return attribute_speech(analysis or speech(), "source-hash", turns() if intervals is None else intervals,
                            method="fixture")


def test_speaker_switch_inside_asr_segment_keeps_words_and_mixed_identity():
    analysis = speech()
    original = analysis.model_dump()
    result = attribution(analysis)
    assert analysis.model_dump() == original
    assert result.segments[0].status == "mixed"
    assert [w.speaker_ids for w in result.segments[0].words] == [["voice_00"], ["voice_01"]]
    assert result.segments[1].status == "assigned"
    assert result.segments[1].speaker_ids == ["voice_01"]
    assert all(i.status == "unknown" and i.character_name is None for i in result.identities)


def test_overlap_and_poor_coverage_are_not_promoted_to_named_single_speaker():
    overlap = attribution(intervals=[dict(start=0, end=4, speaker_id="a"),
                                     dict(start=.2, end=.8, speaker_id="b")])
    assert overlap.segments[0].words[0].status == "overlap"
    partial = attribution(intervals=[dict(start=0, end=.1, speaker_id="a")])
    assert partial.segments[0].words[0].status == "unknown"
    assert partial.segments[0].status == "unknown"


@pytest.mark.parametrize("second_start", [0.25, 1.0])
def test_sparse_asr_words_do_not_erase_another_voice_in_segment(second_start):
    analysis = speech()
    analysis.segments[0].words = analysis.segments[0].words[:1]
    result = attribution(analysis, intervals=[dict(start=0, end=1, speaker_id="a"),
                                            dict(start=second_start, end=4, speaker_id="b")])
    assert result.segments[0].speaker_ids == ["a", "b"]
    assert result.segments[0].status == ("overlap" if second_start < 1 else "mixed")


@pytest.mark.parametrize("bad", [
    [dict(start=-1, end=1, speaker_id="a")],
    [dict(start=0, end=5, speaker_id="a")],
    [dict(start=0, end=float("nan"), speaker_id="a")],
])
def test_invalid_diarization_clock_fails_before_attribution(bad):
    with pytest.raises(ValueError):
        attribution(intervals=bad)


def test_companion_rejects_other_source_changed_words_and_forged_assignments():
    from clipflow.dialogue.speakers import validate_attribution
    data = attribution().model_dump(mode="json")
    assert validate_attribution(data, speech(), "source-hash").source_id == "source-hash"
    with pytest.raises(ValueError, match="source|transcript"):
        validate_attribution(data, speech(), "another-source")
    changed = speech()
    changed.segments[0].text = "Different words"
    with pytest.raises(ValueError, match="transcript"):
        validate_attribution(data, changed, "source-hash")
    forged = copy.deepcopy(data)
    forged["segments"][0]["words"][0]["speaker_ids"] = ["voice_01"]
    with pytest.raises(ValueError, match="assignment"):
        validate_attribution(forged, speech(), "source-hash")


def test_explicit_identity_reference_needs_own_voice_evidence_and_source():
    from clipflow.dialogue.speakers import bind_references
    result = attribution()
    references = dict(source_id="source-hash", transcript_sha256=result.transcript_sha256, identities=[dict(
        speaker_id="voice_01", character_name="Sam", evidence_segment_indexes=[1], reason="Editor reference",
    )])
    bound = bind_references(result, references)
    assert next(i for i in bound.identities if i.speaker_id == "voice_01").status == "reference"
    assert result.identities[1].status == "unknown"
    with pytest.raises(ValueError, match="transcript"):
        bind_references(result, dict(references, transcript_sha256="stale"))
    references["identities"][0]["speaker_id"] = "voice_00"
    with pytest.raises(ValueError, match="evidence"):
        bind_references(result, references)
    references["source_id"] = "different"
    with pytest.raises(ValueError, match="source"):
        bind_references(result, references)


def test_model_names_are_inferred_with_evidence_and_cannot_override_reference():
    from clipflow.dialogue.speakers import apply_identity_response, bind_references, prepare_identity_request
    result = attribution()
    request = prepare_identity_request(speech(), result, "Scene involving Sam")
    assert "not identify the speaker" in request.system_prompt
    proposed = result.model_dump(mode="json")["identities"]
    proposed[1].update(character_name="Sam", status="inferred", evidence_segment_indexes=[1],
                       reason="Self-introduction")
    def response(items):
        return json.dumps(dict(source_id=result.source_id, transcript_sha256=result.transcript_sha256,
                               identities=items))

    applied = apply_identity_response(result, response(proposed))
    assert applied.identities[1].status == "inferred"
    with pytest.raises(ValueError, match="evidence"):
        bad = copy.deepcopy(proposed)
        bad[1]["evidence_segment_indexes"] = [0]
        apply_identity_response(result, response(bad))
    with pytest.raises(ValueError, match="source|transcript"):
        apply_identity_response(result, json.dumps(dict(source_id="different", transcript_sha256="stale",
                                                       identities=proposed)))
    bound = bind_references(result, dict(source_id="source-hash", transcript_sha256=result.transcript_sha256,
                                        identities=[dict(
        speaker_id="voice_01", character_name="Alex", evidence_segment_indexes=[1], reason="Reference",
    )]))
    with pytest.raises(ValueError, match="reference"):
        apply_identity_response(bound, response(proposed))


@pytest.mark.parametrize("indexes", [[True], [-1], [1, 1]])
def test_identity_evidence_indexes_are_unambiguous_original_integer_indexes(indexes):
    from clipflow.dialogue.speakers import SpeakerIdentity
    with pytest.raises(ValueError):
        SpeakerIdentity(speaker_id="voice_01", character_name="Sam", status="inferred",
                        evidence_segment_indexes=indexes, reason="Self introduction")


def test_annotated_moment_and_story_requests_receive_voice_evidence_without_rewriting():
    from clipflow.dialogue.preparation.moments import prepare_moment_requests
    from clipflow.dialogue.story.sequences import prepare_sequence_request
    raw = attribution().model_dump(mode="json")
    requests = prepare_moment_requests(speech(), "source-hash", speaker_attribution=raw)
    assert requests[0].storyboard["speaker_attribution"]["segments"][0]["status"] == "mixed"
    assert requests[0].storyboard["speaker_attribution"]["segments"][0]["words"][0]["word"] == "Hello"
    assert requests[0].storyboard["segments"][0]["text"] == "Hello there"
    report = dict(moments=[], transcript=speech().model_dump(), speaker_attribution=raw)
    request = prepare_sequence_request(report, "A character portrait")
    assert request.storyboard["speaker_attribution"]["source_id"] == "source-hash"
    assert request.storyboard["speaker_attribution"]["segments"][0]["words"][1]["word"] == "there"


def test_cli_registers_speaker_preparation_without_model_backend_imports():
    from clipflow.interfaces.parser import build_parser
    args = build_parser().parse_args([
        "attribute-speakers", "--video", "v.mp4", "--transcript", "transcript.json",
        "--turns", "turns.json", "--output-dir", "out", "--prepare-only",
    ])
    assert args.prepare_only and args.turns.name == "turns.json"


def test_prepare_review_preserves_transcript_and_binds_retained_turns(tmp_path):
    from clipflow.application.speaker_transcripts import build_speaker_review
    from clipflow.catalog import fingerprint_source
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source identity fixture")
    analysis = speech()
    analysis.file_path = str(source)
    original = analysis.model_dump(mode="json")
    transcript = tmp_path / "input.json"
    transcript.write_text(json.dumps(original), encoding="utf-8")
    retained = tmp_path / "turns.json"
    retained.write_text(json.dumps(dict(source_id=fingerprint_source(source), method="fixture", turns=turns())),
                        encoding="utf-8")
    result = build_speaker_review(source, transcript, tmp_path / "out", turns_path=retained)
    saved = json.loads(Path(result["transcript"]).read_text(encoding="utf-8"))
    assert {k: saved[k] for k in original} == original
    assert saved["speaker_attribution"]["segments"][0]["status"] == "mixed"
    assert Path(result["request"]).is_file()
    assert "voice_00" in Path(result["review"]).read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="new|exist"):
        build_speaker_review(source, transcript, tmp_path / "out", turns_path=retained)


@pytest.mark.parametrize("case", ["stale_companion", "retained_duration"])
def test_review_rejects_stale_annotated_input_and_wrong_retained_audio_clock(tmp_path, case):
    from clipflow.application.speaker_transcripts import build_speaker_review
    from clipflow.catalog import fingerprint_source

    source, transcript, retained = (tmp_path / p for p in ("source.mp4", "input.json", "turns.json"))
    source.write_bytes(b"original source")
    analysis = speech()
    analysis.file_path = str(source)
    document = analysis.model_dump(mode="json")
    if case == "stale_companion":
        from clipflow.dialogue.speakers import attribute_speech
        document["speaker_attribution"] = attribute_speech(
            analysis, fingerprint_source(source), turns(), method="fixture").model_dump(mode="json")
        source.write_bytes(b"replacement source")
    transcript.write_text(json.dumps(document), encoding="utf-8")
    retained.write_text(json.dumps(dict(source_id=fingerprint_source(source), method="fixture", turns=turns(),
                                        decoded_duration=50 if case == "retained_duration" else analysis.duration)),
                        encoding="utf-8")
    with pytest.raises(ValueError, match="source|duration"):
        build_speaker_review(source, transcript, tmp_path / "out", turns_path=retained)
    assert not (tmp_path / "out").exists()


def test_review_reuse_preserves_existing_explicit_reference_names(tmp_path):
    from clipflow.application.speaker_transcripts import build_speaker_review
    from clipflow.catalog import fingerprint_source
    from clipflow.dialogue.speakers import attribute_speech, bind_references

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source fixture")
    analysis = speech()
    analysis.file_path = str(source)
    attributed = attribute_speech(analysis, fingerprint_source(source), turns(), method="fixture")
    attributed = bind_references(attributed, dict(source_id=attributed.source_id,
        transcript_sha256=attributed.transcript_sha256, identities=[dict(speaker_id="voice_01", character_name="Sam",
            evidence_segment_indexes=[1], reason="Editor reference")]))
    transcript = tmp_path / "annotated.json"
    transcript.write_text(json.dumps(dict(analysis.model_dump(mode="json"),
                                         speaker_attribution=attributed.model_dump(mode="json"))), encoding="utf-8")
    retained = tmp_path / "turns.json"
    retained.write_text(json.dumps(dict(source_id=attributed.source_id, method="fixture", turns=turns())), encoding="utf-8")
    result = build_speaker_review(source, transcript, tmp_path / "out", turns_path=retained)
    saved = json.loads(Path(result["transcript"]).read_text(encoding="utf-8"))
    assert saved["speaker_attribution"]["identities"][1]["character_name"] == "Sam"
    assert saved["speaker_attribution"]["identities"][1]["status"] == "reference"
