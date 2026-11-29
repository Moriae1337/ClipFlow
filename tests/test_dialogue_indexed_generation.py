"""Opt-in indexed dialogue reaches the existing story and edit pipeline."""

import json
from pathlib import Path

import pytest
from tests.catalog_fixtures import library as library
from tests.test_dialogue_moments import proposal
from tests.test_editing_dialogue_generation import Provider
from tests.test_editing_dialogue_generation import generation as generation
from tests.test_editing_dialogue_timing import prepared as prepared


class IndexedProvider(Provider):
    def generate(self, request, repair_hint=None):
        kind = request.response_schema.__name__
        if kind == "DialogueQueryPlan":
            self.requests.append(request)
            return json.dumps(
                dict(status="ready", queries=["thought fight"], explanation="Resolve and conflict")
            )
        if kind == "RetrievedMomentSelection":
            self.requests.append(request)
            evidence = request.storyboard["evidence"]["windows"][0]
            assert request.storyboard["music_context"]["start"] == 10
            return json.dumps(
                dict(status="ready", moments=[dict(proposal(), transcript_id=evidence["transcript_id"])])
            )
        return super().generate(request, repair_hint)


def test_indexed_generation_produces_an_edit_and_resumes_without_dispatch(generation):
    run, args, _ = generation
    provider = IndexedProvider()
    options = dict(args, dialogue_retrieval=True, voice_budget_seconds=4.5)
    result = run(**options, provider=provider, max_model_dispatches=12)
    assert result["status"] == "planned", result
    report = json.loads(Path(result["dialogue_report"]).read_text())
    assert report["voice_budget_seconds"] == 4.5
    assert report["retrieval"]["voice_budget_source"] == "explicit"
    source = json.loads((Path(result["job"]) / "moments" / "moments.json").read_text())
    # A short transcript fits the evidence budget, so no keywords are planned.
    assert source["retrieval"]["queries"] == []
    assert source["retrieval"]["evidence_mode"] == "full_transcript"
    assert not any(r.response_schema.__name__ == "DialogueQueryPlan" for r in provider.requests)
    sequence = next(r for r in provider.requests if r.response_schema.__name__ == "DialogueSequenceSelection")
    assert sequence.storyboard["voice_budget_seconds"] == 4.5
    assert sequence.storyboard["version"] == 2
    assert "scene_context" not in sequence.storyboard
    calls = len(provider.requests)
    again = run(**options, provider=provider, max_model_dispatches=0)
    assert again["status"] == "planned" and again["new_model_dispatches"] == 0
    assert len(provider.requests) == calls


def test_manual_keywords_skip_query_planning(generation):
    run, args, _ = generation
    provider = IndexedProvider()
    result = run(
        **dict(args, dialogue_retrieval=True, dialogue_keywords="thought fight"),
        provider=provider,
        max_model_dispatches=12,
    )
    assert result["status"] == "planned", result
    assert not any(r.response_schema.__name__ == "DialogueQueryPlan" for r in provider.requests)


def test_story_budget_rejects_sum_of_individually_fitting_cues():
    from tests.test_editing_dialogue_story import moments, selection

    from clipflow.dialogue.models import DialogueSequenceSelection
    from clipflow.dialogue.story.sequences import validate_sequence_selection

    rows = moments()
    data = DialogueSequenceSelection.model_validate(selection(rows))
    longest = max(m["option"]["source_end"] - m["option"]["source_start"] for m in rows)
    with pytest.raises(ValueError, match="total voice budget"):
        validate_sequence_selection(data, rows, voice_budget_seconds=longest)


def test_connected_agent_can_complete_indexed_generation(generation, monkeypatch, tmp_path):
    import time
    from types import SimpleNamespace

    from tests.test_semantic_catalog_search import Encoder

    from clipflow.application import generate
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.contracts.inference import ModelRequest

    _, args, _ = generation
    monkeypatch.setattr(generate, "LocalTextEncoder", Encoder)
    jobs, provider = EditJobs(Workspace(tmp_path)), IndexedProvider()
    try:
        job_id = jobs.start_edit(
            [str(args["video_path"])],
            str(args["audio_path"]),
            brief=args["theme"],
            duration=4.5,
            catalog_path=str(args["catalog_path"]),
            dialogue=True,
            dialogue_retrieval=True,
            voice_budget_seconds=4.5,
            transcript_path=str(args["transcript_path"]),
            max_model_requests=12,
        )["job_id"]
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            state = jobs.status(job_id, wait_seconds=0.02)
            if state["state"] == "awaiting_model":
                pending = jobs.request(job_id)
                for card in pending["scene_cards"]:
                    jobs.card(job_id, pending["request_id"], card["scene_id"])
                request = ModelRequest(
                    pending["system_prompt"],
                    pending["storyboard"],
                    [],
                    SimpleNamespace(__name__=pending["response_schema"]["title"]),
                )
                jobs.submit(job_id, pending["request_id"], provider.generate(request))
            if not state["active"]:
                break
        assert state["state"] == "completed", state
        assert not any(r.response_schema.__name__ == "DialogueQueryPlan" for r in provider.requests)
        assert any(r.response_schema.__name__ == "RetrievedMomentSelection" for r in provider.requests)
    finally:
        jobs.close()


def test_cli_exposes_retrieval_options():
    from clipflow.interfaces.parser import build_parser

    args = build_parser().parse_args(
        [
            "generate",
            "--video",
            "source.mp4",
            "--audio",
            "music.wav",
            "--output",
            "edit.mp4",
            "--dialogue",
            "--dialogue-retrieval",
            "--voice-budget",
            "6",
            "--dialogue-keywords",
            "die kill",
        ]
    )
    assert args.dialogue_retrieval and args.voice_budget == 6 and args.dialogue_keywords == "die kill"


def direct_review(generation):
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.contracts.speech import SpeechAnalysis
    from clipflow.dialogue.store import save_transcript

    _, args, _ = generation
    analysis = SpeechAnalysis.model_validate_json(args["transcript_path"].read_text())
    with SourceCatalog(args["catalog_path"]) as catalog:
        tid = save_transcript(catalog.connection, fingerprint_source(args["video_path"]), analysis)
    retrieval = dict(
        catalog_path=str(args["catalog_path"]),
        transcript_ids=[tid],
        keywords="thought fight",
        brief=args["theme"],
        target_duration_seconds=20,
        voice_budget_seconds=8,
        music_context=dict(start=10, end=14.5),
    )
    return args, analysis, retrieval


def test_retrieval_preserves_the_separate_per_candidate_duration_cap(generation):
    from clipflow.application.dialogue_reviews import build_dialogue_review

    args, analysis, retrieval = direct_review(generation)
    provider = IndexedProvider()
    result = build_dialogue_review(
        args["video_path"],
        analysis,
        args["output_path"].parent / "cap-review",
        provider=provider,
        cache_root=args["output_path"].parent / "cap-cache",
        max_model_requests=10,
        max_duration=2,
        export_audio=False,
        retrieval=retrieval,
    )
    assert provider.requests[0].storyboard["voice_budget_seconds"] == 2
    # Live 260a1aad: moments over the cap are left out instead of stopping the edit.
    assert result["status"] == "insufficient_context" and result["moment_count"] == 0
    # The one moment was over the cap twice: asked once more, then reported, never raised.
    assert sum(r.response_schema.__name__ == "RetrievedMomentSelection" for r in provider.requests) == 2


def test_retrieval_resume_rejects_changed_speaker_identity_evidence(generation):
    from clipflow.application.dialogue_reviews import build_dialogue_review
    from clipflow.catalog import fingerprint_source
    from clipflow.dialogue.speakers import attribute_speech, bind_references

    args, analysis, retrieval = direct_review(generation)
    base = attribute_speech(
        analysis,
        fingerprint_source(args["video_path"]),
        [dict(start=0, end=analysis.duration, speaker_id="voice_00")],
        method="fixture",
    )

    def named(name):
        return bind_references(
            base,
            dict(
                source_id=base.source_id,
                transcript_sha256=base.transcript_sha256,
                identities=[
                    dict(
                        speaker_id="voice_00",
                        character_name=name,
                        evidence_segment_indexes=[0],
                        reason="Editor reference",
                    )
                ],
            ),
        ).model_dump(mode="json")

    provider = IndexedProvider()
    options = dict(
        provider=provider,
        cache_root=args["output_path"].parent / "speaker-cache",
        max_model_requests=10,
        export_audio=False,
        retrieval=retrieval,
    )
    directory = args["output_path"].parent / "speaker-review"
    assert (
        build_dialogue_review(
            args["video_path"], analysis, directory, speaker_attribution=named("First"), **options
        )["status"]
        == "review_ready"
    )
    calls = len(provider.requests)
    with pytest.raises(ValueError, match="configuration changed"):
        build_dialogue_review(
            args["video_path"], analysis, directory, speaker_attribution=named("Revised"), **options
        )
    assert len(provider.requests) == calls


def test_model_insufficient_context_stays_distinct_through_generation_and_resume(generation):
    class NoChoice(IndexedProvider):
        def generate(self, request, repair_hint=None):
            if request.response_schema.__name__ == "RetrievedMomentSelection":
                self.requests.append(request)
                return json.dumps(dict(status="insufficient_context", moments=[]))
            return super().generate(request, repair_hint)

    run, args, _ = generation
    provider = NoChoice()
    result = run(**dict(args, dialogue_retrieval=True), provider=provider, max_model_dispatches=12)
    assert result["status"] == "insufficient_context"
    assert Path(result["evidence"]).is_file()
    calls = len(provider.requests)
    again = run(**dict(args, dialogue_retrieval=True), provider=provider, max_model_dispatches=0)
    assert again["status"] == "insufficient_context" and len(provider.requests) == calls


def test_candidate_cap_does_not_mask_invalid_total_story_budget(generation):
    from clipflow.application.dialogue_reviews import build_dialogue_review

    args, analysis, retrieval = direct_review(generation)
    retrieval.update(target_duration_seconds=4, voice_budget_seconds=8)
    provider = IndexedProvider()
    with pytest.raises(ValueError, match="cannot exceed"):
        build_dialogue_review(
            args["video_path"],
            analysis,
            args["output_path"].parent / "invalid-budget",
            provider=provider,
            cache_root=args["output_path"].parent / "invalid-cache",
            max_duration=2,
            export_audio=False,
            retrieval=retrieval,
        )
    assert not provider.requests


def test_without_a_budget_the_voice_may_fill_the_edit(generation):
    run, args, _ = generation
    result = run(**dict(args, dialogue_retrieval=True), provider=IndexedProvider(), max_model_dispatches=12)
    assert result["status"] == "planned", result
    report = json.loads(Path(result["dialogue_report"]).read_text())
    assert report["voice_budget_seconds"] == args["duration"]
    assert report["retrieval"]["voice_budget_source"] == "default_edit_length"
