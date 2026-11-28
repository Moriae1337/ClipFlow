"""CLI argument definitions without loading media or model implementations."""

import argparse
from functools import partial
from pathlib import Path
from typing import cast

from clipflow.planning.defaults import DEFAULT_TARGET_THEME


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        prog="clipflow",
        description="ClipFlow: AI-assisted first-cut generator for video editors.",
    )
    # argparse accepts callable factories; its stub only accepts parser classes.
    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands",
        parser_class=cast(
            type[argparse.ArgumentParser], partial(argparse.ArgumentParser, allow_abbrev=False)
        ),
    )

    inspect_parser = subparsers.add_parser(
        "inspect-plan", help="Review the exact source frames used by an existing edit plan."
    )
    inspect_parser.add_argument("--plan", "-p", type=Path, required=True)
    inspect_parser.add_argument("--output-dir", "-o", type=Path)
    inspect_parser.add_argument("--cache-dir", type=Path)

    describe_parser = subparsers.add_parser(
        "describe-scenes", help="Review short descriptions of a small source-scene sample."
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
        "--max-frames", type=int, default=12, help="Maximum frames per 2fps grid: 3–24 (default: 12)."
    )
    describe_parser.add_argument(
        "--director-provider", choices=["gemini", "openai", "anthropic"], default="openai"
    )
    describe_parser.add_argument("--model")
    describe_parser.add_argument("--api-key")
    describe_parser.add_argument("--cache-dir", type=Path)
    describe_parser.add_argument(
        "--refresh-descriptions",
        action="store_true",
        help="Regenerate descriptions through the API, replacing cached entries.",
    )
    describe_parser.add_argument(
        "--prepare-only", action="store_true", help="Export cards without making any API requests."
    )

    import_parser = subparsers.add_parser(
        "import-videos", help="Inventory videos recursively without scene analysis or model calls."
    )
    import_parser.add_argument("--folder", type=Path, required=True)
    import_parser.add_argument("--catalog", type=Path, default=Path(".clipflow-library/catalog.sqlite3"))

    library_parser = subparsers.add_parser(
        "index-library", help="Inventory a folder and resume durable scene indexing without AI calls."
    )
    library_parser.add_argument("--folder", type=Path, required=True)
    library_parser.add_argument("--catalog", type=Path, default=Path(".clipflow-library/catalog.sqlite3"))
    library_parser.add_argument("--retry-failed", action="store_true", help="Retry failed jobs once this run.")
    library_parser.add_argument("--decoder-threads", type=int, default=0,
                               help="FFmpeg threads per window decoder: 0=automatic, 1–16=explicit limit.")
    library_parser.add_argument("--workers", type=int, default=8, help="Concurrent CPU windows: 1–16 (default: 8).")
    library_parser.add_argument("--window-seconds", type=float,
                                help="Window length, 0–600 seconds (default: 60). Existing plans keep their size.")
    status_parser = subparsers.add_parser("library-status", help="Show durable indexing progress and failures.")
    status_parser.add_argument("--catalog", type=Path, default=Path(".clipflow-library/catalog.sqlite3"))

    index_parser = subparsers.add_parser(
        "index-source", help="Persist reusable source analysis without model calls."
    )
    index_parser.add_argument("--video", "-v", type=Path, required=True)
    index_parser.add_argument("--catalog", type=Path, default=Path(".clipflow-library/catalog.sqlite3"))
    index_parser.add_argument("--workers", type=int, default=8, help="Concurrent CPU windows: 1–16 (default: 8).")

    source_descriptions = subparsers.add_parser(
        "describe-source", help="Describe catalog scenes in resumable batches."
    )
    source_descriptions.add_argument("--video", "-v", type=Path, required=True)
    source_descriptions.add_argument(
        "--catalog", type=Path, default=Path(".clipflow-library/catalog.sqlite3")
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
    source_descriptions.add_argument("--max-frames", type=int, default=12, help="Sample cap per card: 3–24.")
    source_descriptions.add_argument(
        "--director-provider", choices=["openai", "gemini", "anthropic"], default="openai"
    )
    source_descriptions.add_argument("--model")
    source_descriptions.add_argument("--api-key")
    source_descriptions.add_argument("--request-timeout", type=float)
    source_descriptions.add_argument(
        "--prepare-only", action="store_true", help="Persist cards and review without model calls."
    )
    source_descriptions.add_argument("--review-path", type=Path)

    source_review = subparsers.add_parser(
        "review-source", help="Review persisted catalog descriptions without a provider."
    )
    source_review.add_argument("--video", "-v", type=Path, required=True)
    source_review.add_argument("--catalog", type=Path, default=Path(".clipflow-library/catalog.sqlite3"))
    source_review.add_argument("--review-path", type=Path)

    gen_parser = subparsers.add_parser("generate", help="Build a resumable edit through the source catalog.")
    gen_parser.add_argument("--video", type=Path, required=True)
    gen_parser.add_argument("--audio", type=Path, required=True)
    gen_parser.add_argument("--output", type=Path, required=True)
    gen_parser.add_argument("--catalog", type=Path, default=Path(".clipflow-library/catalog.sqlite3"))
    gen_parser.add_argument("--theme", default=DEFAULT_TARGET_THEME)
    gen_parser.add_argument("--duration", type=float, default=40)
    gen_parser.add_argument(
        "--max-model-dispatches",
        type=int,
        default=0,
        help="Total fresh request ceiling across job resumes; default zero permits cached requests only.",
    )
    gen_parser.add_argument(
        "--music-interpretation",
        type=Path,
        help="Existing audio interpretation cache enabling adaptive pacing; no new audio request.",
    )
    gen_parser.add_argument("--render-preview", action="store_true")
    gen_parser.add_argument(
        "--dialogue",
        action="store_true",
        help="Generate a complete original-voice trial with selected stems; requires audition.",
    )
    gen_parser.add_argument(
        "--transcript",
        type=Path,
        help="Existing source SpeechAnalysis JSON; requires --dialogue. Otherwise uses local ASR.",
    )
    gen_parser.add_argument(
        "--dialogue-retrieval",
        action="store_true",
        help="Use bounded transcript retrieval for dialogue; requires --dialogue.",
    )
    gen_parser.add_argument(
        "--voice-budget",
        type=float,
        help="Total source speech seconds including padding; requires --dialogue-retrieval.",
    )
    gen_parser.add_argument(
        "--dialogue-keywords",
        help="Optional literal keywords; otherwise one bounded query-planning request is used.",
    )
    gen_parser.add_argument(
        "--director-provider", choices=["openai", "gemini", "anthropic"], default="openai"
    )
    gen_parser.add_argument("--model")
    gen_parser.add_argument("--api-key")
    gen_parser.add_argument("--request-timeout", type=float)

    search_parser = subparsers.add_parser(
        "search-source", help="Search descriptions locally, with optional cached visual checks."
    )
    search_parser.add_argument("--video", "-v", type=Path, required=True)
    search_parser.add_argument("--catalog", type=Path, default=Path(".clipflow-library/catalog.sqlite3"))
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
    search_parser.add_argument(
        "--verify-visual",
        action="store_true",
        help="Verify budgeted candidates in one cached vision-model request; may incur API charges.",
    )
    search_parser.add_argument(
        "--director-provider", choices=["openai", "gemini", "anthropic"], default="openai"
    )
    search_parser.add_argument("--model")
    search_parser.add_argument("--api-key")
    search_parser.add_argument("--request-timeout", type=float)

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
    speakers.add_argument("--director-provider", choices=["openai", "gemini", "anthropic"], default="openai")
    speakers.add_argument("--model")
    speakers.add_argument("--api-key")
    speakers.add_argument("--request-timeout", type=float)

    library = subparsers.add_parser(
        "generate-library", help="First cut across library descriptions; optional explicit global AI fusion."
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
        "--duration", type=float, default=40, help="Target seconds, rounded to frames: 1–120."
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
    fusion.add_argument("--ai-fusion", action="store_true", help="Request global editorial selection; may incur API charges.")
    library.add_argument("--director-provider", choices=["openai", "gemini", "anthropic"], default="openai")
    library.add_argument("--model")
    library.add_argument("--api-key")
    library.add_argument("--request-timeout", type=float)
    library.add_argument("--render-preview", action="store_true")

    audit=subparsers.add_parser("audit-library-cut",help="Prepare final trim/cut image evidence; optional explicit AI review.")
    audit.add_argument("--cut-dir",type=Path,required=True,help="Library output containing plan.json and report.json.")
    audit.add_argument("--output-dir",type=Path,required=True,help="New audit directory; source edit remains unchanged.")
    audit_mode=audit.add_mutually_exclusive_group()
    audit_mode.add_argument("--ai-audit",action="store_true",help="Review all sampled cards with a model; may incur API charges.")
    audit_mode.add_argument("--audit-response",type=Path,help="Apply a saved response bound to the exact prepared evidence.")
    audit.add_argument("--director-provider",choices=["openai","gemini","anthropic"],default="openai")
    audit.add_argument("--model")
    audit.add_argument("--api-key")
    audit.add_argument("--request-timeout",type=float)

    step = subparsers.add_parser("step", help="Run one pipeline step on files, or list the steps.")
    step.add_argument("step", nargs="?", help="Step name from --list.")
    step.add_argument("--list", action="store_true", help="Print every step with its inputs and output.")
    step.add_argument("--in", dest="inputs", action="append", default=[], metavar="KEY=VALUE",
                      help="One step input; repeat for each.")
    step.add_argument("--out", type=Path, help="New output file.")

    return parser
