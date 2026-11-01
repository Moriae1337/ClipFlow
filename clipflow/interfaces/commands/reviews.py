"""Reviews command execution and publication."""

import json
import logging

from clipflow.bootstrap import create_director_provider
from clipflow.contracts.plan import EditPlan
from clipflow.infrastructure.cache import VideoAnalysisCache
from clipflow.infrastructure.cache_store import default_cache_dir
from clipflow.scenes import export_scene_description_review, export_selected_clip_review
from clipflow.tracing import trace_run


def handle_inspect_plan(args) -> int:
    """Export selected trims from a saved plan; return one on input/I/O errors."""
    try:
        plan_path = args.plan.resolve()
        edit_plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
        base_name = plan_path.name.removesuffix(".edit_plan.json")
        if base_name == plan_path.name:
            base_name = plan_path.stem
        output_dir = (args.output_dir or plan_path.parent / f"{base_name}.selected_clips").resolve()
        video_cache = VideoAnalysisCache((args.cache_dir or default_cache_dir()).expanduser().resolve())
        index_path = export_selected_clip_review(edit_plan, output_dir, video_cache)
        print(json.dumps({"status": "success", "review": str(index_path), "num_clips": len(edit_plan.clips)}))
        return 0
    except (OSError, ValueError) as error:
        logging.error("Could not inspect edit plan: %s", error)
        return 1


def handle_describe_scenes(args) -> int:
    """Export source-scene evidence and optional descriptions with a saved trace.

    :returns: Zero on success, one on export/provider failure.
    """
    output_dir = args.output_dir.expanduser().resolve()
    with trace_run("describe_scenes") as trace:
        try:
            provider = (
                None
                if args.prepare_only
                else create_director_provider(args.director_provider, api_key=args.api_key, model=args.model)
            )
            cache = VideoAnalysisCache((args.cache_dir or default_cache_dir()).expanduser().resolve())
            index = export_scene_description_review(
                args.video,
                output_dir,
                cache,
                provider=provider,
                limit=args.limit,
                sampling=args.sampling,
                max_frames=args.max_frames,
                refresh_descriptions=args.refresh_descriptions,
            )
            print(
                json.dumps({"status": "success", "review": str(index), "api_requested": provider is not None})
            )
            trace.status = "ok"
            return 0
        except Exception as error:
            trace.status = "error"
            logging.exception("Could not describe scenes: %s", error)
            return 1
        finally:
            trace.write_safely(output_dir / "trace.json")
