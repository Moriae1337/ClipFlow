"""Build bounded, resumable voice-story auditions from intact moment reviews."""

import hashlib
import json
from pathlib import Path

from clipflow.application.editing.cache import cached_catalog_request
from clipflow.application.editing.job import CatalogJob, _BudgetExhausted
from clipflow.catalog.cache import description_lock, fingerprint_source
from clipflow.dialogue.models import DialogueSequenceSelection
from clipflow.dialogue.reviews import export_story_audio, moment_review_html
from clipflow.dialogue.story.sequences import prepare_sequence_request, split_valid_proposals, story_repair_hint
from clipflow.infrastructure.json_io import write_json_atomic


def load_moment_review(path: Path) -> dict:
    """Read only a completed, hash-verified moment stage and its original-source assets."""
    path = Path(path)
    if path.name != "moments.json" or path.is_symlink():
        raise ValueError("Provide a completed moments.json review")
    state_path = path.parent / "state.json"
    with description_lock(state_path):
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not state["stages"].get("moments", {}).get("sha256"):
            raise ValueError("A completed moment review is required")
        _, data = CatalogJob(path.parent, state_path, state).step(
            "moments",
            lambda target: None,
            dict(source_id=state["identity"]["source_id"], transcript=state["identity"]["transcript"]),
        )
    if fingerprint_source(Path(data["source"])) != data["source_id"]:
        raise ValueError("Moment review source changed")
    return data


def load_story_review(path: Path, workspace_root=None) -> tuple[dict, Path]:
    """Verify a completed story stage and its unchanged original moment evidence."""
    path = Path(path)
    if path.name != "stories.json" or path.is_symlink():
        raise ValueError("Provide a completed stories.json review")
    state_path = path.parent / "state.json"
    with description_lock(state_path):
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not state["stages"].get("stories", {}).get("sha256"):
            raise ValueError("A completed story review is required")
        _, data = CatalogJob(path.parent, state_path, state).step("stories", lambda target: None)
    origin = Path(state["identity"]["input_path"])
    if workspace_root is not None:
        for item in (path, origin, Path(data["source"])):
            item.resolve().relative_to(Path(workspace_root).resolve())
        nested = json.loads(origin.read_text(encoding="utf-8"))
        Path(nested["source"]).resolve().relative_to(Path(workspace_root).resolve())
    if hashlib.sha256(origin.read_bytes()).hexdigest() != state["identity"]["input_sha256"]:
        raise ValueError("Original moment review changed")
    source = load_moment_review(origin)
    if data["moments"] != source["moments"] or data["source_id"] != source["source_id"]:
        raise ValueError("Story source evidence changed")
    return data, origin


def build_dialogue_story_review(
    moments_report,
    brief,
    directory,
    *,
    provider,
    cache_root,
    max_model_requests=1,
    export_audio=True,
    scene_context=None,
    overview_context=None,
):
    """Propose ordered original voice stories without musical or visual acceptance.

    :param max_model_requests: Durable cumulative dispatch ceiling for this story directory.
    """
    if type(max_model_requests) is not int or not 0 <= max_model_requests <= 100:
        raise ValueError("Use 0-100 model requests")
    moments_report, directory = Path(moments_report).resolve(), Path(directory).resolve()
    source = load_moment_review(moments_report)
    source_hash = hashlib.sha256(moments_report.read_bytes()).hexdigest()
    request = prepare_sequence_request(
        source,
        brief,
        scene_context=scene_context,
        overview_context=overview_context,
    )
    identity = dict(
        version=1,
        input_sha256=source_hash,
        input_path=str(moments_report),
        provider=provider.name,
        model=provider.model,
        export_audio=export_audio,
        prompt=request.system_prompt,
        payload=request.storyboard,
        schema=DialogueSequenceSelection.model_json_schema(),
    )
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "state.json"
    with description_lock(state_path):
        state = (
            json.loads(state_path.read_text(encoding="utf-8"))
            if state_path.exists()
            else dict(identity=identity, attempts=[], stages={}, published={})
        )
        if state["identity"] != identity:
            raise ValueError("Story input or configuration changed")
        job = CatalogJob(directory, state_path, state)
        job.save()

        def publish(path):
            if source["moments"]:
                budgeted = job.budgeted_provider(provider, max_model_requests)
                raw, _ = cached_catalog_request(cache_root, request, budgeted, "dialogue-sequences")
                selection = DialogueSequenceSelection.model_validate_json(raw)
                valid, rejected = split_valid_proposals(
                    selection, source["moments"], voice_budget_seconds=source.get("voice_budget_seconds")
                )
                if selection.proposals and not valid:
                    # Live 8ddc51f9: all three stories missed a line's earlier context; ask once more.
                    hint = story_repair_hint(rejected, source["moments"])
                    try:
                        raw, _ = cached_catalog_request(
                            cache_root, request, budgeted, "dialogue-sequences", repair_hint=hint
                        )
                    except _BudgetExhausted:
                        pass  # No budget for a second answer: report the rejected stories as they are.
                    else:
                        selection = DialogueSequenceSelection.model_validate_json(raw)
                        valid, rejected = split_valid_proposals(
                            selection, source["moments"], voice_budget_seconds=source.get("voice_budget_seconds")
                        )
                selection = selection.model_copy(
                    update=dict(proposals=valid, status="ready" if valid else "insufficient_context")
                )
            else:
                rejected = []
                selection = DialogueSequenceSelection(
                    status="insufficient_context",
                    explanation="The moment review contains no usable candidates.",
                    proposals=[],
                )
            load_moment_review(moments_report)
            if hashlib.sha256(moments_report.read_bytes()).hexdigest() != source_hash:
                raise ValueError("Moment review changed during story selection")
            artifacts, stories = {}, []
            by_id = {m["option"]["cue_id"]: m for m in source["moments"]}
            for index, proposal in enumerate(selection.proposals):
                story = dict(proposal=proposal.model_dump(mode="json"), audio_status="not_requested")
                text = directory / f"story-{index + 1}.txt"
                if text.is_symlink():
                    raise ValueError("Story text changed to a symlink")
                text.write_text(
                    "\n\n".join(by_id[beat.cue_id]["option"]["text"] for beat in proposal.beats),
                    encoding="utf-8",
                )
                story["text"] = text.name
                artifacts[text.name] = hashlib.sha256(text.read_bytes()).hexdigest()
                if export_audio:
                    filename = f"story-{index + 1}.wav"
                    destination = directory / filename
                    if destination.is_symlink():
                        raise ValueError("Story audition changed to a symlink")
                    audio = [by_id[beat.cue_id].get("audio") for beat in proposal.beats]
                    if any(
                        not name or Path(name).name != name or name not in source["artifacts"]
                        for name in audio
                    ):
                        raise ValueError("Selected moments need verified original audio auditions")
                    export_story_audio([moments_report.parent / name for name in audio], destination)
                    artifacts[filename] = hashlib.sha256(destination.read_bytes()).hexdigest()
                    story.update(audio=filename, audio_status="exported_original_mix")
                stories.append(story)
            data = dict(
                source,
                stories=stories,
                brief=brief.strip(),
                explanation=selection.explanation,
                rejected_proposals=rejected,
                outcome="proposals_ready" if stories else "no_story",
                semantic_approval=False,
                selection_provider=provider.name,
                selection_model=provider.model,
                artifacts=artifacts,
            )
            if "scene_context" in request.storyboard:
                data["scene_context"] = request.storyboard["scene_context"]
            html = directory / "index.html"
            if html.is_symlink():
                raise ValueError("Story review changed to a symlink")
            html.write_text(moment_review_html(data), encoding="utf-8")
            artifacts[html.name] = hashlib.sha256(html.read_bytes()).hexdigest()
            load_moment_review(moments_report)
            if hashlib.sha256(moments_report.read_bytes()).hexdigest() != source_hash:
                raise ValueError("Moment review changed during audio export")
            write_json_atomic(path, data, ensure_ascii=False)

        try:
            report, data = job.step("stories", publish)
        except _BudgetExhausted:
            return job.result("budget_exhausted")
        return job.result(
            "review_ready",
            report=str(report),
            review=str(directory / "index.html"),
            outcome=data["outcome"],
            proposal_count=len(data["stories"]),
        )
