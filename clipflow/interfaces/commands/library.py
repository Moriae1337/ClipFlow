"""Library first-cut CLI with explicit optional global model planning."""

import json
import logging

from clipflow.application.editing.library import generate_library_cut


def handle_generate_library(args):
    """Generate a reviewable draft; never silently succeed without a plan."""
    try:
        fusion_provider = None
        if args.ai_fusion:
            from clipflow.interfaces.commands.providers import create_provider

            fusion_provider = create_provider(args)
        result = generate_library_cut(
            args.catalog,
            args.audio,
            args.output_dir,
            queries=args.query,
            duration=args.duration,
            render=args.render_preview,
            max_candidates=args.max_candidates,
            max_source_share=args.max_source_share,
            fps=args.fps,
            scene_workers=args.scene_workers,
            refresh_inspection=args.refresh_inspection,
            brief=args.brief,
            prepare_fusion=args.prepare_fusion,
            fusion_provider=fusion_provider,
            fusion_response=args.fusion_response,
        )
        print(json.dumps(result))
        return 0 if result["status"] in ("planned", "rendered", "prepared") else 1
    except Exception as error:
        logging.error("Library first cut failed: %s", error)
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1
