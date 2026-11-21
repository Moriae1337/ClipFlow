"""Run resumable catalog generation and publish progress and traces."""

import json
import logging
from pathlib import Path

from clipflow.application.generate import generate_edit
from clipflow.interfaces.commands.providers import create_provider
from clipflow.observability import ProgressReporter
from clipflow.tracing import trace_run


def handle_generate(args) -> int:
    """Run the resumable catalog coordinator with an explicit cumulative request ceiling."""
    try:
        provider = create_provider(args)
        progress_path = args.output.with_suffix(".progress.json")
        protected = [
            args.video.resolve(),
            args.audio.resolve(),
            args.catalog.resolve(),
            args.output.resolve(),
        ]
        if args.music_interpretation is not None:
            protected.append(args.music_interpretation.resolve())
        if args.transcript is not None:
            protected.append(args.transcript.resolve())
        if progress_path.is_symlink() or progress_path.resolve() in protected:
            raise ValueError("Progress output must be separate from source inputs and catalog")
        reporter = ProgressReporter(progress_path)
        with trace_run("generate") as trace:
            result = generate_edit(
                video_path=args.video,
                audio_path=args.audio,
                output_path=args.output,
                catalog_path=args.catalog,
                theme=args.theme,
                provider=provider,
                duration=args.duration,
                max_model_dispatches=args.max_model_dispatches,
                interpretation_path=args.music_interpretation,
                render=args.render_preview,
                progress=reporter,
                dialogue=args.dialogue,
                transcript_path=args.transcript,
                **(
                    dict(
                        dialogue_retrieval=getattr(args, "dialogue_retrieval", False),
                        voice_budget_seconds=getattr(args, "voice_budget", None),
                        dialogue_keywords=getattr(args, "dialogue_keywords", None),
                    )
                    if getattr(args, "dialogue_retrieval", False)
                    or getattr(args, "voice_budget", None) is not None
                    or getattr(args, "dialogue_keywords", None) is not None
                    else {}
                ),
            )
        if result.get("job"):
            trace.write_safely(Path(result["job"]) / "trace.json")
        success = result["status"] in ("planned", "rendered", "draft_needs_review")
        reporter(100 if success else 0, result["status"], "success" if success else "error")
        print(json.dumps(result))
        return 0 if success else 1
    except Exception as error:
        logging.error("Catalog edit failed: %s", error)
        print(json.dumps(dict(status="error", message=str(error))))
        return 1
