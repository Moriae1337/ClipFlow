"""CLI argument definitions without loading media or model implementations."""

import argparse
from functools import partial
from pathlib import Path
from typing import cast, get_args

from clipflow.application.model_setup import ModelProfile
from clipflow.infrastructure.asset_paths import DEFAULTS
from clipflow.planning.defaults import DEFAULT_EDIT_SECONDS
from clipflow.scenes.settings import DESCRIPTION_FRAME_LIMIT, MAX_DESCRIPTION_FRAMES, MIN_DESCRIPTION_FRAMES

# argparse retains this object only when --catalog is omitted.
DEFAULT_CATALOG = Path(".clipflow-library/catalog.sqlite3")


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        prog="clipflow",
        description="ClipFlow: Video editing tools for agents.",
    )
    # argparse accepts callable factories; its stub only accepts parser classes.
    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands",
        parser_class=cast(
            type[argparse.ArgumentParser], partial(argparse.ArgumentParser, allow_abbrev=False)
        ),
    )

    live = subparsers.add_parser("live", help="Watch local preview renders or publish a finished MP4.")
    live.add_argument("video", nargs="?", type=Path, help="Open a local video as V0.")
    live.add_argument("--project", type=Path, help="Open a ClipFlow workspace and its output/live history.")
    live.add_argument("--folder", type=Path, default=Path("output/live"), help="Dedicated preview directory.")
    live.add_argument("--begin", metavar="TITLE", help="Start a new native preview session before rendering.")
    live.add_argument("--status", metavar="TEXT", help="Report the current public task without opening a window.")
    live.add_argument("--publish", type=Path, metavar="MP4", help="Add a finished revision and exit.")
    live.add_argument("--at", type=float, help="Mark agent activity in seconds on the latest preview.")
    live.add_argument("--note", help="Public edit note for the agent marker.")
    live.add_argument("--point", nargs=2, type=float, metavar="XY", help="Relative image coordinates from 0 to 1.")
    live.add_argument("--check", action="store_true", help="Check what the native player needs and exit.")
    live.add_argument("--browser", action="store_true", help="Use the browser instead of the Windows player.")
    live.add_argument("--qt", action="store_true", help="Use the cross-platform player (needs the player extra).")
    live.add_argument("--port", type=int, default=8765, help="Local player port (0 selects a free port).")
    live.add_argument("--no-open", action="store_true", help="Print the player URL without opening it.")

    blender = subparsers.add_parser("blender", help="Review or run a trusted Blender scene.")
    blender.add_argument("action", choices=["preview", "render", "live"])
    blender.add_argument("--request", type=Path, required=True, help="Workspace JSON request.")
    blender.add_argument("--approve-sha256", help="Execute only the reviewed input digest.")

    inspect_parser = subparsers.add_parser(
        "inspect-plan", help="Review the exact source frames used by an existing edit plan."
    )
    inspect_parser.add_argument("--plan", "-p", type=Path, required=True)
    inspect_parser.add_argument("--output-dir", "-o", type=Path)
    inspect_parser.add_argument("--cache-dir", type=Path)

    describe_parser = subparsers.add_parser(
        "describe-scenes", help="Export cards for a small source-scene sample."
    )
    describe_parser.add_argument("--video", "-v", type=Path, required=True)
    describe_parser.add_argument("--output-dir", "-o", type=Path, required=True)
    describe_parser.add_argument("--limit", type=int, default=6, help="Sample 1–30 candidates (default: 6).")
    describe_parser.add_argument(
        "--sampling",
        choices=["three", "2fps"],
        default="2fps",
        help="Three-frame cards or bounded 2 fps chronological grids (default: 2fps).",
    )
    describe_parser.add_argument(
        "--max-frames", type=int, default=DESCRIPTION_FRAME_LIMIT,
        help=f"Maximum frames per 2fps grid: {MIN_DESCRIPTION_FRAMES}–{MAX_DESCRIPTION_FRAMES} "
             f"(default: {DESCRIPTION_FRAME_LIMIT}).",
    )
    describe_parser.add_argument("--cache-dir", type=Path)
    describe_parser.add_argument(
        "--prepare-only", action="store_true", help="Export cards (default)."
    )

    import_parser = subparsers.add_parser(
        "import-videos", help="Inventory videos recursively without scene analysis or model calls."
    )
    import_parser.add_argument("--folder", type=Path, required=True)
    import_parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)

    library_parser = subparsers.add_parser(
        "index-library", help="Inventory a folder and resume durable scene indexing without AI calls."
    )
    library_parser.add_argument("--folder", type=Path, required=True)
    library_parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    library_parser.add_argument("--retry-failed", action="store_true", help="Retry failed jobs once this run.")
    library_parser.add_argument("--decoder-threads", type=int, default=0,
                               help="FFmpeg threads per window decoder: 0=automatic, 1–16=explicit limit.")
    library_parser.add_argument("--workers", type=int, default=8, help="Concurrent CPU windows: 1–16 (default: 8).")
    library_parser.add_argument("--window-seconds", type=float,
                                help="Window length, 0–600 seconds (default: 60). Existing plans keep their size.")
    status_parser = subparsers.add_parser("library-status", help="Show durable indexing progress and failures.")
    status_parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)

    index_parser = subparsers.add_parser(
        "index-source", help="Persist reusable source analysis without model calls."
    )
    index_parser.add_argument("--video", "-v", type=Path, required=True)
    index_parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    index_parser.add_argument("--workers", type=int, default=8, help="Concurrent CPU windows: 1–16 (default: 8).")

    source_descriptions = subparsers.add_parser(
        "describe-source", help="Prepare catalog cards for the connected agent."
    )
    source_descriptions.add_argument("--video", "-v", type=Path, required=True)
    source_descriptions.add_argument(
        "--catalog", type=Path, default=DEFAULT_CATALOG
    )
    description_selection = source_descriptions.add_mutually_exclusive_group()
    description_selection.add_argument(
        "--limit", type=int, default=5, help="Sample 1–1000 indexed scenes (default: 5)."
    )
    description_selection.add_argument(
        "--additional", type=int, help="Describe at most this many new scenes; requires --job."
    )
    source_descriptions.add_argument(
        "--job", type=Path, help="Immutable JSON job manifest; reuse this path to resume."
    )
    source_descriptions.add_argument(
        "--batch-size", type=int, default=5, help="Scenes per model request: 1–10."
    )
    source_descriptions.add_argument(
        "--max-frames", type=int, default=DESCRIPTION_FRAME_LIMIT,
        help=f"Sample cap per card: {MIN_DESCRIPTION_FRAMES}–{MAX_DESCRIPTION_FRAMES}.",
    )
    source_descriptions.add_argument(
        "--prepare-only", action="store_true", help="Persist cards and review without model calls."
    )
    source_descriptions.add_argument("--review-path", type=Path)

    source_review = subparsers.add_parser(
        "review-source", help="Review persisted catalog descriptions without a provider."
    )
    source_review.add_argument("--video", "-v", type=Path, required=True)
    source_review.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    source_review.add_argument("--review-path", type=Path)

    search_parser = subparsers.add_parser(
        "search-source", help="Search descriptions locally."
    )
    search_parser.add_argument("--video", "-v", type=Path, required=True)
    search_parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    search_parser.add_argument(
        "--query",
        action="append",
        required=True,
        help="Plain-text visual need; repeat for separate needs (1–8).",
    )
    search_parser.add_argument(
        "--output", "-o", type=Path, required=True, help="New JSON report; HTML uses the same basename."
    )
    search_parser.add_argument("--limit", type=int, default=6, help="Maximum lexical hits per query: 1–50.")
    search_parser.add_argument(
        "--max-results", type=int, default=30, help="Shared image budget: 1–30 distinct shots."
    )
    search_parser.add_argument(
        "--min-duration",
        type=float,
        default=0,
        help="Minimum raw candidate seconds; safe spans are not inspected.",
    )
    search_parser.add_argument("--recipe-id", help="Optional exact description recipe ID.")
    search_parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Rebuild the whole catalog's derived search index before searching.",
    )
    search_parser.add_argument(
        "--search-mode",
        choices=["lexical", "semantic", "hybrid"],
        default="lexical",
        help="Optional local embeddings; lexical remains the default.",
    )
    search_parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.30,
        help="Provisional minimum cosine for semantic candidates; not confidence.",
    )
    assets = subparsers.add_parser("assets", help="Manage shared asset directories.")
    libraries = assets.add_subparsers(dest="action", required=True)
    libraries.add_parser("list", help="Show effective paths and availability.")
    choose = libraries.add_parser("set", help="Use an existing directory for one library.")
    choose.add_argument("kind", choices=list(DEFAULTS))
    choose.add_argument("path", type=Path)
    reset = libraries.add_parser("reset", help="Restore the default path without deleting files.")
    reset.add_argument("kind", choices=list(DEFAULTS))

    workspace = subparsers.add_parser("workspace", help="Manage local workspace registrations.")
    actions = workspace.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="Register an existing project directory.")
    add.add_argument("name")
    add.add_argument("path", type=Path)
    actions.add_parser("list", help="List registered project directories.")
    remove = actions.add_parser("remove", help="Forget a name without deleting files.")
    remove.add_argument("name")

    models = subparsers.add_parser("models", help="Check local weights or explicitly fetch missing files.")
    models.add_argument("action", choices=["check", "fetch"])
    models.add_argument("profile", choices=list(get_args(ModelProfile)))

    cache_parser = subparsers.add_parser("cache", help="Inspect or clear the local video cache.")
    cache_parser.add_argument("action", choices=["info", "clear"])
    cache_parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Cache directory (default: user-level ClipFlow cache).",
    )

    speakers = subparsers.add_parser(
        "attribute-speakers",
        help="Attribute an unchanged transcript to source-local voices and character names.",
    )
    speakers.add_argument("--video", type=Path, required=True)
    speakers.add_argument("--transcript", type=Path, required=True)
    speakers.add_argument("--output-dir", type=Path, required=True)
    speakers.add_argument("--turns", type=Path, help="Reuse source-fingerprinted diarization JSON.")
    speakers.add_argument("--segmentation-model", type=Path)
    speakers.add_argument("--embedding-model", type=Path)
    speakers.add_argument("--num-speakers", type=int)
    speakers.add_argument("--threshold", type=float, default=0.5)
    speakers.add_argument("--references", type=Path, help="Explicit source-bound character/voice references.")
    speakers.add_argument(
        "--context", default="", help="Context for tentative character names; never identity proof."
    )
    mode = speakers.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare-only", action="store_true", help="Publish voice evidence without identity-model calls."
    )
    mode.add_argument(
        "--response", type=Path, help="Apply a saved structured identity response without API calls."
    )

    library = subparsers.add_parser(
        "generate-library", help="First cut across library descriptions; optionally apply saved fusion decisions."
    )
    library.add_argument("--catalog", type=Path, required=True)
    library.add_argument("--audio", type=Path, required=True)
    library.add_argument(
        "--output-dir", type=Path, required=True, help="New directory for plan, report and HTML review."
    )
    library.add_argument(
        "--query", action="append", required=True, help="Plain-text need; repeat for 1–8 needs."
    )
    library.add_argument(
        "--duration", type=float, default=DEFAULT_EDIT_SECONDS, help="Target seconds, rounded to frames: 1–120."
    )
    library.add_argument("--max-candidates", type=int, default=32, help="Shared inspected-shot budget: 1–64.")
    library.add_argument(
        "--max-source-share",
        type=float,
        default=0.5,
        help="Fraction of frames per content identity, rounded up to one frame.",
    )
    library.add_argument("--fps", type=int, choices=[24, 30, 60], default=30)
    library.add_argument("--refresh-inspection", action="store_true", help="Re-measure selected safe spans instead of reusing verified inspection cache.")
    library.add_argument("--scene-workers", type=int, help="Parallel scene inspectors: 1–8; default auto (up to 4).")
    library.add_argument("--brief", default="", help="Global editorial intent, up to 4000 characters.")
    fusion = library.add_mutually_exclusive_group()
    fusion.add_argument("--prepare-fusion", action="store_true", help="Export global context/request without AI calls or a plan.")
    fusion.add_argument("--fusion-response", type=Path, help="Apply a saved context-bound fusion response.")
    library.add_argument("--render-preview", action="store_true")

    audit=subparsers.add_parser("audit-library-cut",help="Prepare final trim/cut image evidence; optionally apply a saved review.")
    audit.add_argument("--cut-dir",type=Path,required=True,help="Library output containing plan.json and report.json.")
    audit.add_argument("--output-dir",type=Path,required=True,help="New audit directory; source edit remains unchanged.")
    audit.add_argument("--audit-response",type=Path,help="Apply a saved response bound to the exact prepared evidence.")

    step = subparsers.add_parser("step", help="Run one pipeline step on files, or list the steps.")
    step.add_argument("step", nargs="?", help="Step name from --list.")
    step.add_argument("--list", action="store_true", help="Print every step with its inputs and output.")
    step.add_argument("--in", dest="inputs", action="append", default=[], metavar="KEY=VALUE",
                      help="One step input; repeat for each.")
    step.add_argument("--out", type=Path, help="New output file.")

    return parser
