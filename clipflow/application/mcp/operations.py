"""Compose existing media operations for a connected-agent editing session."""

import json
from pathlib import Path
from uuid import uuid4

from clipflow.application.generate import generate_edit
from clipflow.application.model_recording import ModelRecording
from clipflow.contracts.plan import EditPlan
from clipflow.infrastructure.cache import VideoAnalysisCache
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.observability import run_logging
from clipflow.rendering import render_preview
from clipflow.scenes import export_selected_clip_review
from clipflow.tracing import trace_run


class EditOperations:
    """Run media work independently of MCP transport and job synchronization."""

    def generate(self, job, progress):
        """Inject the connected model and retain exact requests, answers, and trace."""
        with trace_run("mcp_generate") as trace, run_logging(job.directory / "edit.log", trace.run_id):
            try:
                model = ModelRecording(job.model, job.directory / "model_requests")
                result = self._catalog(job, model, progress)
                trace.status = "ok"
                return result
            except BaseException:
                trace.status = "error"
                raise
            finally:
                trace.write_safely(job.directory / "edit.trace.json")

    def _catalog(self, job, model, progress):
        """Reuse catalog operations with connected-agent answers and private plan publication."""
        result = generate_edit(
            job.videos[0],
            job.audio,
            job.directory / "catalog.mp4",
            catalog_path=job.workspace.contained(job.catalog_path),
            theme=job.brief,
            provider=model,
            duration=job.duration,
            max_model_dispatches=job.max_model_requests,
            scene_workers=job.scene_workers,
            description_workers=job.description_workers,
            interpretation_path=job.music_interpretation_path,
            block_selection_path=job.block_selection_path,
            music_start=job.music_start,
            progress=progress,
            **(
                dict(
                    dialogue=True,
                    transcript_path=job.transcript_path,
                    check_cancelled=lambda: progress(30, "Preparing complete original dialogue"),
                    **(
                        dict(
                            dialogue_retrieval=True,
                            voice_budget_seconds=job.voice_budget_seconds,
                            dialogue_keywords=job.dialogue_keywords,
                        )
                        if job.dialogue_retrieval
                        else {}
                    ),
                )
                if job.dialogue_enabled
                else {}
            ),
        )
        write_json_atomic(job.directory / "catalog.result.json", result, ensure_ascii=False, overwrite=False)
        if result["status"] not in ("planned", "draft_needs_review"):
            raise ValueError("Catalog planning stopped: " + result["status"] + "; stage evidence is retained")
        progress(95, "Catalog plan ready; awaiting final publication")
        return EditPlan.model_validate_json(Path(result["plan"]).read_text(encoding="utf-8"))

    def song(self, job, progress, chapter_ready=lambda chapter: None,
             next_revision=lambda blocked, close: None, revision_finished=lambda outcome: None):
        """Edit the whole song in chapters with connected-agent answers, recording every exchange."""
        from clipflow.application.editing.song import make_song_edit

        with trace_run("mcp_song") as trace, run_logging(job.directory / "edit.log", trace.run_id):
            try:
                result = make_song_edit(
                    job.videos[0],
                    job.audio,
                    job.directory,
                    catalog_path=job.workspace.contained(job.catalog_path),
                    brief=job.brief,
                    provider=ModelRecording(self._song_model(job), job.directory / "model_requests"),
                    block_maps=sorted((job.workspace.root / "output" / "mcp").glob("*/block_map.json")),
                    episode_maps=sorted((job.workspace.root / "output" / "mcp").glob("*/episode_map.json")),
                    dialogue=job.dialogue_enabled,
                    voice_budget_seconds=job.voice_budget_seconds,
                    **(job.song_settings or {}),
                    max_model_dispatches=job.max_model_requests,
                    scene_workers=job.scene_workers,
                    description_workers=job.description_workers,
                    progress=progress,
                    chapter_ready=chapter_ready,
                    next_revision=next_revision,
                    revision_finished=revision_finished,
                )
                trace.status = "ok"
            except BaseException:
                trace.status = "error"
                raise
            finally:
                trace.write_safely(job.directory / "edit.trace.json")
        plan = result.pop("edit_plan")
        outputs = {k: result[k] for k in ("plan", "preview", "map_outline", "block_map")}
        outputs.update(report=str(job.directory / "song.result.json"), chapters=result["chapters"])
        if result["review"]:
            outputs["draft_review"] = outputs["report"]
        if result.get("voice_story"):
            outputs["voice_story"] = result["voice_story"]
        if result["unmet_brief_parts"]:
            outputs["unmet_brief_parts"] = result["unmet_brief_parts"]
        return plan, outputs

    def _song_model(self, job):
        """Return the agent, the agent with image-only requests routed to the chosen model, or that model alone."""
        if not getattr(job, "vision_provider", None):
            return job.model
        from clipflow.application.mcp.routing import RoutedModel
        from clipflow.bootstrap import create_vision_provider

        api = create_vision_provider(job.vision_provider, job.workspace.root,
                                     url=getattr(job, "local_url", None), model=getattr(job, "local_model", None))
        # "all": the agent only starts the job; every answer comes from this model.
        return api if getattr(job, "model_scope", "images") == "all" else RoutedModel(job.model, api)

    def step(self, job) -> dict:
        """Run one model step of the pipeline with connected-agent answers, recording every exchange."""
        from clipflow.application import steps

        provider = ModelRecording(job.model, job.directory / "model_requests")
        return steps.run_step(job.step_name, job.step_inputs, job.step_output, provider=provider)

    def block_map(self, job) -> Path:
        """Summarize source blocks with connected-agent answers, recording every exchange."""
        from clipflow.application.editing.block_map import map_source_blocks

        destination = job.directory / "block_map.json"
        map_source_blocks(
            job.videos[0],
            job.workspace.contained(job.catalog_path),
            provider=ModelRecording(job.model, job.directory / "model_requests"),
            output_path=destination,
            block_indexes=job.block_indexes,
            speech=job.speech,
            workers=job.description_workers,
        )
        return destination

    def block_selection(self, job) -> Path:
        """Choose block-map blocks for the job brief, recording every exchange."""
        from clipflow.application.editing.block_selection import select_map_blocks

        destination = job.directory / "block_selection.json"
        select_map_blocks(
            job.workspace.contained(job.block_map_path),
            job.brief,
            provider=ModelRecording(job.model, job.directory / "model_requests"),
            output_path=destination,
            duration=job.duration or None,
        )
        return destination

    def map_outline(self, job) -> Path:
        """Plan song-length chapters for the job brief, recording every exchange."""
        from clipflow.application.editing.map_outline import outline_map

        result = outline_map(
            job.workspace.contained(job.block_map_path),
            job.audio,
            job.workspace.contained(job.catalog_path),
            job.brief,
            provider=ModelRecording(job.model, job.directory / "model_requests"),
            output_dir=job.directory,
        )
        return Path(result["output"])

    def episode_map(self, job) -> Path:
        """Group the job's block map into story episodes, recording every exchange."""
        from clipflow.application.editing.episode_map import map_episodes

        result = map_episodes(
            job.workspace.contained(job.block_map_path),
            job.workspace.contained(job.catalog_path),
            provider=ModelRecording(job.model, job.directory / "model_requests"),
            output_dir=job.directory,
        )
        return Path(result["output"])

    def block_descriptions(self, job) -> Path:
        """Describe shots of the chosen blocks with connected-agent answers and write a report."""
        from clipflow.application.editing.block_selection import describe_selected_blocks

        destination = job.directory / "block_descriptions.json"
        result = describe_selected_blocks(
            job.videos[0],
            job.workspace.contained(job.catalog_path),
            job.workspace.contained(job.block_selection_path),
            provider=ModelRecording(job.model, job.directory / "model_requests"),
        )
        write_json_atomic(destination, result, ensure_ascii=False, overwrite=False)
        return destination

    def _cache(self, job):
        return VideoAnalysisCache(job.workspace.contained(job.workspace.root / ".clipflow-cache" / "mcp"))

    def publish(self, job, result) -> dict:
        """Publish validated plans only at the job's synchronized completion boundary."""
        destination = job.directory / "preview.edit_plan.json"
        write_json_atomic(destination, result.model_dump(mode="json"), ensure_ascii=False)
        outputs = {
            "plan": str(destination),
            "trace": str(job.directory / "edit.trace.json"),
            "log": str(job.directory / "edit.log"),
            "catalog_timing": str(job.directory / "catalog.timing.json"),
            "catalog_report": str(job.directory / "catalog.result.json"),
        }
        dialogue = job.directory / "catalog.dialogue.json"
        if job.dialogue_enabled and dialogue.is_file():  # A music-only fallback has no dialogue report.
            outputs["dialogue_report"] = str(dialogue)
        report = job.directory / "catalog.result.json"
        if report.is_file() and json.loads(report.read_text(encoding="utf-8"))["status"] == "draft_needs_review":
            # The plan is a full-length draft; flagged shots and reasons live in the catalog report.
            outputs["draft_review"] = str(report)
        return outputs

    def render(self, job) -> Path:
        """Render to a private staging destination before cancellation-aware publication."""
        staging = job.directory / f"preview-{uuid4().hex}.pending.mp4"
        return Path(render_preview(job.result, str(staging)))

    def inspect(self, job) -> Path:
        """Prepare selected-cut review in a fresh staging directory."""
        staging = job.directory / f"inspection-{uuid4().hex}.pending"
        export_selected_clip_review(job.result, staging, self._cache(job))
        return staging
