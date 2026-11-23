"""Ordinary dialogue generation preserves full stories across durable resumes."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.catalog_fixtures import library as library
from tests.test_dialogue_moments import proposal, transcript
from tests.test_dialogue_music_fit import wav
from tests.test_editing_dialogue_story import selection
from tests.test_editing_dialogue_timing import JointProvider
from tests.test_editing_dialogue_timing import prepared as prepared
from tests.test_semantic_catalog_search import Encoder

from clipflow.dialogue.models import IsolatedDialogue


class Provider(JointProvider):
    def generate(self, request, repair_hint=None):
        kind, data = request.response_schema.__name__, request.storyboard
        if kind == "DialogueMomentSelection":
            self.requests.append(request)
            return json.dumps(dict(status="ready", moments=[proposal()]))
        if kind == "DialogueSequenceSelection":
            self.requests.append(request)
            rows = [dict(option=m) for m in data["moments"]]
            return json.dumps(selection(rows))
        if kind == "DialogueMusicFit":
            self.requests.append(request)
            return json.dumps(
                dict(
                    selected_proposal=None,
                    assessments=[
                        dict(
                            proposal_index=0,
                            verdict="needs_audition",
                            relation="reinforce",
                            reason="Unknown delivery requires listening",
                            region_start=10.0,
                            region_end=14.5,
                        )
                    ],
                )
            )
        return super().generate(request, repair_hint)


class Separator:
    def __init__(self):
        self.selected = []

    def isolate(self, options, output_dir):
        self.selected.extend(options)
        output_dir.mkdir(parents=True, exist_ok=True)
        result = {}
        for option in options:
            path = output_dir / (option.cue_id + ".wav")
            wav(path, option.source_end - option.source_start)
            result[option.cue_id] = IsolatedDialogue(str(path), 0, option.source_end - option.source_start)
        return result


def test_annotated_transcript_reaches_moment_story_visual_and_final_voice_report(generation):
    from clipflow.catalog import fingerprint_source
    from clipflow.contracts.speech import SpeechAnalysis
    from clipflow.dialogue.speakers import attribute_speech, bind_references

    run, args, _ = generation
    path = args["transcript_path"]
    original = json.loads(path.read_text())
    analysis = SpeechAnalysis.model_validate(original)
    attribution = attribute_speech(analysis, fingerprint_source(args["video_path"]),
                                  [dict(start=0, end=analysis.duration, speaker_id="voice_00")], method="fixture")
    attribution = bind_references(attribution, dict(source_id=attribution.source_id,
                                                   transcript_sha256=attribution.transcript_sha256, identities=[dict(
        speaker_id="voice_00", character_name="Reference hero", evidence_segment_indexes=[0],
        reason="Editor-supplied voice example",
    )]))
    path.write_text(json.dumps(dict(original, speaker_attribution=attribution.model_dump(mode="json"))))
    provider = Provider()
    result = run(**args, provider=provider, max_model_dispatches=8)
    assert result["status"] == "planned", result
    for request in provider.requests:
        if request.response_schema.__name__ in ("DialogueMomentSelection", "DialogueSequenceSelection"):
            assert request.storyboard["speaker_attribution"]["identities"][0]["character_name"] == "Reference hero"
    voice_outline = next(r for r in provider.requests if r.response_schema.__name__ == "DialogueVisualOutline")
    assert voice_outline.storyboard["voice_script"][0]["speaker_attribution"]["identities"][0]["status"] == "reference"
    report = json.loads(Path(result["dialogue_report"]).read_text())
    assert report["voices"][0]["speaker_attribution"]["identities"][0]["character_name"] == "Reference hero"
    assert {k: json.loads(path.read_text())[k] for k in original} == original


@pytest.fixture
def generation(prepared, monkeypatch, tmp_path):
    from clipflow.application import generate
    from clipflow.application.editing import dialogue_generation as coordinator

    _, previous = prepared
    source = tmp_path / "source.mp4"
    text = tmp_path / "transcript.json"
    text.write_text(transcript(source).model_dump_json())
    monkeypatch.setattr(
        coordinator,
        "analyze_music_with_activity",
        lambda *a, **k: SimpleNamespace(music=SimpleNamespace(best_start=10, best_end=14.5, duration=20)),
    )
    monkeypatch.setattr(coordinator, "render_preview", lambda p, dest: Path(dest).write_bytes(b"render"))
    separator = Separator()
    monkeypatch.setattr("clipflow.bootstrap.create_dialogue_separator", lambda: separator)
    return (
        generate.generate_edit,
        dict(
            video_path=source,
            audio_path=previous["audio"],
            output_path=tmp_path / "final.mp4",
            catalog_path=previous["catalog_path"],
            theme="Find resolve",
            duration=4.5,
            dialogue=True,
            transcript_path=text,
            encoder=Encoder(),
        ),
        separator,
    )


@pytest.mark.parametrize("workers", [1, 4])
def test_dialogue_inspections_receive_scene_workers(generation, monkeypatch, workers):
    from clipflow.application.editing import planning, preflight

    run, args, _ = generation
    calls = []

    def inspect(ids, shots, **kwargs):
        calls.append(kwargs["scene_workers"])
        return {str(i): [(s.source_start, s.source_end)] for i, s in enumerate(shots)}

    for owner in (planning, preflight):
        monkeypatch.setattr(owner, "inspect_visual_sources", inspect)
    result = run(**args, provider=Provider(), max_model_dispatches=8, scene_workers=workers)
    assert result["status"] == "planned"
    # The later capacity check reuses the preflight's cached spans.
    assert calls == [workers]


def test_one_opt_in_run_and_zero_budget_resume(generation):
    run, args, separator = generation
    provider = Provider()
    result = run(**args, provider=provider, max_model_dispatches=8, render=True)
    assert result["status"] == "rendered", result
    assert result["model_dispatches"] == 7
    plan = json.loads(Path(result["plan"]).read_text())
    report = json.loads(Path(result["dialogue_report"]).read_text())
    assert len(plan["dialogue_overlays"]) == len(separator.selected) == 1
    assert report["quality_status"] == "needs_audition" and not report["semantic_approval"]
    assert report["voices"][0]["text"] == "I thought... I could not fight again."
    assert report["voices"][0]["audio_asset"] == plan["dialogue_overlays"][0]["asset_path"]
    assert report["voices"][0]["mix_kind"] == "selected_separated_stem"
    assert plan["dialogue_overlays"][0]["timeline_start"] >= 10
    assert Path(result["preview"]).read_bytes() == b"render"
    calls = len(provider.requests)
    again = run(**args, provider=provider, max_model_dispatches=0, render=True)
    assert again["new_model_dispatches"] == 0 and len(provider.requests) == calls
    assert len(separator.selected) == 1


def test_catalog_scenes_reach_story_choice_and_saved_evidence(generation):
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog, fingerprint_source

    run, args, _ = generation
    provider = Provider()
    result = run(**args, provider=provider, max_model_dispatches=7)
    assert result["status"] == "planned", result
    request = next(r for r in provider.requests if r.response_schema.__name__ == "DialogueSequenceSelection")
    context = request.storyboard["scene_context"]
    with SourceCatalog(args["catalog_path"]) as catalog:
        snapshot = catalog.get_analysis(fingerprint_source(args["video_path"]), SOURCE_ANALYSIS_VERSION)
    assert request.storyboard["version"] == 3
    assert context["source_id"] == snapshot["source_id"]
    assert context["analysis_id"] == snapshot["analysis_id"]
    assert [s["shot_id"] for s in context["scenes"]] == [s["shot_id"] for s in snapshot["shots"]]
    assert [(s["source_start"], s["source_end"]) for s in context["scenes"]] == [(0, 2), (2, 4), (4, 6)]
    assert all(s["description"]["action"] == "Raises hand" for s in context["scenes"])
    report = json.loads(Path(result["dialogue_report"]).read_text())
    stories = json.loads(Path(report["evidence"]["stories"]).read_text())
    assert stories["scene_context"] == context
    prepared = json.loads((Path(result["job"]) / "story-scene-context.json").read_text())
    assert prepared["model_dispatches"] == 0
    assert result["model_dispatches"] == 7


def change_catalog_description(database):
    from clipflow.catalog import SourceCatalog

    with SourceCatalog(database) as catalog:
        row_id, raw = catalog.connection.execute(
            "SELECT rowid, description_json FROM shot_descriptions WHERE status='ready' LIMIT 1"
        ).fetchone()
        description = json.loads(raw)
        description["action"] = "Lowers hand"
        catalog.connection.execute(
            "UPDATE shot_descriptions SET description_json=? WHERE rowid=?",
            (json.dumps(description), row_id),
        )
        catalog.connection.commit()


@pytest.mark.parametrize("budget", [1, 7])
def test_catalog_changes_block_interrupted_or_completed_resume(generation, budget):
    run, args, _ = generation
    provider = Provider()
    first = run(**args, provider=provider, max_model_dispatches=budget)
    assert first["status"] == ("budget_exhausted" if budget == 1 else "planned"), first
    calls = len(provider.requests)
    change_catalog_description(args["catalog_path"])
    with pytest.raises(ValueError, match="Story catalog evidence changed"):
        run(**args, provider=provider, max_model_dispatches=0)
    assert len(provider.requests) == calls


def test_catalog_change_during_story_answer_blocks_publication(generation):
    run, args, separator = generation

    class MutatingProvider(Provider):
        def generate(self, request, repair_hint=None):
            answer = super().generate(request, repair_hint)
            if request.response_schema.__name__ == "DialogueSequenceSelection":
                change_catalog_description(args["catalog_path"])
            return answer

    with pytest.raises(ValueError, match="Story catalog evidence changed"):
        run(**args, provider=MutatingProvider(), max_model_dispatches=7)
    assert not separator.selected
    assert not args["output_path"].with_suffix(".edit_plan.json").exists()


def test_missing_scene_descriptions_stops_before_story_choice(generation):
    from clipflow.application.editing.dialogue_generation import generate_dialogue_edit
    from clipflow.catalog import SourceCatalog

    _, args, separator = generation
    with SourceCatalog(args["catalog_path"]) as catalog:
        catalog.connection.execute("DELETE FROM shot_descriptions")
        catalog.connection.commit()
    provider = Provider()
    result = generate_dialogue_edit(
        args["video_path"],
        args["audio_path"],
        args["output_path"],
        catalog_path=args["catalog_path"],
        theme=args["theme"],
        provider=provider,
        duration=args["duration"],
        max_model_dispatches=7,
        transcript_path=args["transcript_path"],
        encoder=args["encoder"],
    )
    assert result["status"] == "insufficient_context"
    assert result["stage"] == "story_scene_context"
    assert not any(r.response_schema.__name__ == "DialogueSequenceSelection" for r in provider.requests)
    assert not separator.selected


def test_legacy_job_identity_cannot_silently_resume_scene_aware_generation(generation):
    run, args, _ = generation
    provider = Provider()
    first = run(**args, provider=provider, max_model_dispatches=1)
    state_path = Path(first["job"]) / "state.json"
    state = json.loads(state_path.read_text())
    state["identity"].pop("story_context_recipe", None)
    state_path.write_text(json.dumps(state))
    calls = len(provider.requests)
    with pytest.raises(ValueError, match="inputs changed"):
        run(**args, provider=provider, max_model_dispatches=0)
    assert len(provider.requests) == calls


def test_shared_budget_resumes_without_reset(generation):
    run, args, _ = generation
    provider = Provider()
    stopped = run(**args, provider=provider, max_model_dispatches=2)
    assert stopped["status"] == "budget_exhausted" and stopped["model_dispatches"] == 2
    again = run(**args, provider=provider, max_model_dispatches=2)
    assert again["new_model_dispatches"] == 0 and len(provider.requests) == 2
    done = run(**args, provider=provider, max_model_dispatches=7)
    assert done["status"] == "planned" and done["model_dispatches"] == 7


def test_unowned_nested_review_is_not_overwritten(generation):
    run, args, _ = generation
    review = args["output_path"].with_suffix(".catalog-job") / "moments" / "index.html"
    review.parent.mkdir(parents=True)
    review.write_text("USER CONTENT")
    provider = Provider()
    with pytest.raises(ValueError, match="[Uu]nowned"):
        run(**args, provider=provider, max_model_dispatches=8)
    assert review.read_text() == "USER CONTENT" and not provider.requests


@pytest.mark.parametrize("location", ["job", "report"])
def test_transcript_is_protected_as_an_input(generation, location):
    run, args, _ = generation
    target = (
        args["output_path"].with_suffix(".catalog-job") / "joint" / "voice-script.txt"
        if location == "job"
        else args["output_path"].with_suffix(".dialogue.json")
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    original = args["transcript_path"].read_text()
    target.write_text(original)
    args["transcript_path"] = target
    provider = Provider()
    with pytest.raises(ValueError, match="separate|input"):
        run(**args, provider=provider, max_model_dispatches=8)
    assert target.read_text() == original and not provider.requests


def test_stem_changed_during_render_blocks_publication(generation, monkeypatch):
    from clipflow.application.editing import dialogue_generation

    run, args, _ = generation

    def render(plan, destination):
        wav(Path(plan.dialogue_overlays[0].asset_path), 0.1)
        Path(destination).write_bytes(b"render")

    monkeypatch.setattr(dialogue_generation, "render_preview", render)
    with pytest.raises(ValueError, match="stem changed"):
        run(**args, provider=Provider(), max_model_dispatches=8, render=True)
    assert not args["output_path"].with_suffix(".edit_plan.json").exists()


def test_interrupted_publication_reuses_stems_and_model_answers(generation, monkeypatch):
    from clipflow.application.editing import dialogue_generation

    run, args, separator = generation
    original = dialogue_generation.write_json_atomic
    provider, interrupted = Provider(), False

    def write(path, value, **kwargs):
        nonlocal interrupted
        if Path(path) == args["output_path"].with_suffix(".dialogue.json") and not interrupted:
            interrupted = True
            raise OSError("interrupted publication")
        return original(path, value, **kwargs)

    monkeypatch.setattr(dialogue_generation, "write_json_atomic", write)
    with pytest.raises(OSError, match="interrupted"):
        run(**args, provider=provider, max_model_dispatches=8)
    calls = len(provider.requests)
    done = run(**args, provider=provider, max_model_dispatches=0, render=True)
    assert done["status"] == "rendered" and done["new_model_dispatches"] == 0
    assert len(provider.requests) == calls and len(separator.selected) == 1


def test_no_usable_moment_never_falls_back_to_music_only(generation):
    run, args, separator = generation

    class Empty(Provider):
        def generate(self, request, repair_hint=None):
            assert request.response_schema.__name__ == "DialogueMomentSelection"
            self.requests.append(request)
            return json.dumps(dict(status="insufficient_context", moments=[]))

    result = run(**args, provider=Empty(), max_model_dispatches=8)
    assert result["status"] == "no_usable_voice" and not separator.selected
    assert "plan" not in result


@pytest.mark.parametrize("failure", ["missing", "truncated", "cancel"])
def test_separation_failure_never_publishes_partial_voice(generation, monkeypatch, failure):
    run, args, separator = generation
    original = separator.isolate
    cancelled = False

    def isolate(options, directory):
        nonlocal cancelled
        stems = original(options, directory)
        if failure == "missing":
            return {}
        if failure == "truncated":
            wav(Path(next(iter(stems.values())).asset_path), 0.1)
        cancelled = failure == "cancel"
        return stems

    def check():
        if cancelled:
            raise RuntimeError("cancelled")

    monkeypatch.setattr(separator, "isolate", isolate)
    with pytest.raises((ValueError, RuntimeError), match="stem|complete|cancel"):
        run(**args, provider=Provider(), max_model_dispatches=8, check_cancelled=check)
    assert not args["output_path"].with_suffix(".edit_plan.json").exists()


def test_changed_stem_or_transcript_blocks_reuse(generation):
    run, args, _ = generation
    result = run(**args, provider=Provider(), max_model_dispatches=8)
    plan = json.loads(Path(result["plan"]).read_text())
    Path(plan["dialogue_overlays"][0]["asset_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        run(**args, provider=Provider(), max_model_dispatches=0)
    args["transcript_path"].write_text(
        transcript(args["video_path"]).model_copy(update={"language": "uk"}).model_dump_json()
    )
    with pytest.raises(ValueError, match="changed"):
        run(**args, provider=Provider(), max_model_dispatches=0)


def test_cli_and_mcp_expose_explicit_opt_in():
    import inspect

    from clipflow.application.mcp.jobs import EditJobs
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
            "--transcript",
            "speech.json",
        ]
    )
    assert args.dialogue and args.transcript == Path("speech.json")
    parameters = inspect.signature(EditJobs.start_edit).parameters
    assert parameters["dialogue"].default is False and "transcript_path" in parameters


def test_ordinary_dialogue_forwards_chapters_for_longer_edits(generation, monkeypatch):
    from clipflow.application.editing import dialogue_generation

    run, args, _ = generation
    seen = []

    def coordinator(*a, **kwargs):
        seen.append(kwargs)
        return dict(status="planned", model_dispatches=0, new_model_dispatches=0)

    monkeypatch.setattr(dialogue_generation, "generate_dialogue_edit", coordinator)
    run(**dict(args, duration=20), provider=Provider(), max_model_dispatches=8)
    assert seen[0]["chapter_count"] == 2


def test_connected_generation_can_render_and_export_voice_layers(generation, monkeypatch, tmp_path):
    from clipflow.application import generate
    from clipflow.application.mcp import operations
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.contracts.inference import ModelRequest

    _, args, _ = generation
    monkeypatch.setattr(generate, "LocalTextEncoder", Encoder)

    def render(plan, path):
        Path(path).write_bytes(b"mcp-render")
        return path

    monkeypatch.setattr(operations, "render_preview", render)
    jobs, provider = EditJobs(Workspace(tmp_path)), Provider()
    exported = []
    jobs._ae_bridge = SimpleNamespace(
        import_plan=lambda plan, key: exported.append(json.loads(plan.read_text())) or dict(state="completed")
    )
    try:
        job_id = jobs.start_edit(
            [str(args["video_path"])],
            str(args["audio_path"]),
            brief=args["theme"],
            duration=4.5,
            catalog_path=str(args["catalog_path"]),
            dialogue=True,
            transcript_path=str(args["transcript_path"]),
            max_model_requests=8,
        )["job_id"]
        for _ in range(300):
            status = jobs.status(job_id, wait_seconds=0.02)
            if status["state"] == "awaiting_model":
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
            if not status["active"]:
                break
        assert status["state"] == "completed", status
        assert "dialogue_report" in status["outputs"]
        assert jobs.import_to_ae(job_id)["state"] == "completed"
        overlay = exported[0]["dialogue_overlays"][0]
        assert overlay["timeline_start"] >= 10 and overlay["gain"] == 0.75
        jobs.render(job_id)
        for _ in range(150):
            status = jobs.status(job_id, wait_seconds=0.02)
            if not status["active"]:
                break
        assert status["state"] == "completed", status
        assert Path(status["outputs"]["preview"]).read_bytes() == b"mcp-render"
    finally:
        jobs.close()
