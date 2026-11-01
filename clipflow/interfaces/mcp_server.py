"""Start the local MCP process and own application-job shutdown."""

import argparse
import logging
import sys
from pathlib import Path

from clipflow.interfaces.mcp.tools import create_server as create_server
from clipflow.interfaces.mcp.transport import run_stdio as run_stdio


def main(argv=None) -> int:
    """Start a local MCP server with explicit workspace and optional dependencies."""
    parser = argparse.ArgumentParser(description="Control ClipFlow from a connected Codex agent.")
    parser.add_argument(
        "--workspace", type=Path, required=True, help="Root containing allowed source media and outputs."
    )
    args = parser.parse_args(argv)
    if sys.version_info < (3, 10):
        parser.error("ClipFlow MCP requires Python 3.10+; core ClipFlow still supports Python 3.9")
    try:
        import mcp  # noqa: F401
    except ImportError:
        parser.error("Install the optional server dependency with: uv sync --extra mcp")
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    try:
        jobs = EditJobs(Workspace(args.workspace))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    try:
        run_stdio(create_server(jobs))
    finally:
        jobs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
