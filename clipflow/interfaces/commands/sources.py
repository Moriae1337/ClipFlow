"""Index source evidence, prepare descriptions and review stored observations."""

import json
import logging
import sys

from clipflow.application.sources.descriptions import describe_source, review_source
from clipflow.application.sources.indexing import index_source
from clipflow.application.sources.inventory import import_videos
from clipflow.application.sources.library_indexing import index_library, library_status
from clipflow.interfaces.commands.providers import create_provider


def handle_library_indexing(args) -> int:
    """Keep machine-readable results on stdout and per-video progress on stderr."""
    try:
        if args.command == "library-status":
            print(json.dumps(library_status(args.catalog, windowed=args.windowed)))
            return 0
        def progress(job):
            print(json.dumps({key: job[key] for key in ("job_id", "window_id", "path", "status", "attempts", "start_frame", "end_frame") if key in job}),
                  file=sys.stderr, flush=True)
        report = index_library(args.folder, args.catalog, retry_failed=args.retry_failed, progress=progress,
                               workers=args.workers, window_seconds=args.window_seconds, decoder_threads=args.decoder_threads)
        print(json.dumps(report))
        return int(report["inventory"]["counts"]["errors"] > 0 or report["queue"]["counts"]["failed"] > 0)
    except Exception as error:
        logging.error("Library indexing failed: %s", error)
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1


def handle_import_videos(args) -> int:
    """Print a per-file inventory report; partial failures produce exit status one."""
    try:
        report = import_videos(args.folder, args.catalog)
        print(json.dumps(report))
        return int(report["counts"]["errors"] > 0)
    except Exception as error:
        logging.error("Video import failed: %s", error)
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1


def handle_index_source(args) -> int:
    """Index local source evidence and report coverage without making model calls."""
    try:
        result = index_source(args.video, args.catalog, measure_motion=args.measure_motion)
        print(
            json.dumps(
                {
                    "status": "indexed",
                    "catalog": str(args.catalog.resolve()),
                    "source_id": result["source_id"],
                    "analysis_id": result["analysis_id"],
                    "indexing_origin": result["indexing_origin"],
                    "candidates": len(result["shots"]),
                    "motion_profiles": sum(s["motion_profile"] is not None for s in result["shots"]),
                }
            )
        )
        return 0
    except Exception as error:
        logging.error("Source indexing failed: %s", error)
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1


def handle_source_descriptions(args) -> int:
    """Dispatch persistent descriptions or provider-free review."""
    try:
        if args.command == "review-source":
            result = {"review": review_source(args.video, args.catalog, review_path=args.review_path)}
        else:
            provider = create_provider(args)
            result = describe_source(
                args.video,
                args.catalog,
                provider,
                limit=args.limit,
                batch_size=args.batch_size,
                max_frames=args.max_frames,
                prepare_only=args.prepare_only,
                review_path=args.review_path,
                **(
                    {"additional": args.additional, "job_path": args.job}
                    if args.additional is not None or args.job is not None
                    else {}
                ),
            )
        print(json.dumps({"status": "success", **result, "review": str(result["review"])}))
        return 0
    except Exception as error:
        logging.error("Catalog descriptions failed: %s", error)
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1
