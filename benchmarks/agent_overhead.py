"""Measure local guide text and frame latency with no model calls or network access.

Run `python -m benchmarks.agent_overhead` in a checkout. Supply a local video
and one or more start times with at least 30 seconds of footage remaining.
"""

import argparse
import asyncio
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.editing.review.video_inspection import inspect_frames, review_decoder_threads


async def guides(workspace: Path, repeats: int) -> None:
    """Report first use within one server and the median of subsequent calls."""
    server = create_server(SimpleNamespace(workspace=Workspace(workspace)))
    for alias, group, action in (
        ("@picture", "export_edit", "project"),
        ("@effects", "compose_layers", "adjust"),
        ("@layers", "compose_layers", "add"),
        ("@motion", "explore_motion", "render"),
        ("@audio", "mix_audio", "render"),
    ):
        elapsed = []
        for _ in range(repeats + 1):
            start = time.perf_counter()
            result = await server.call_tool("project_context", {"guides": [alias]})
            elapsed.append((time.perf_counter() - start) * 1000)
            text = result[0].text
            fields = json.loads(text)["guides"]
            if not fields or any("error" in entry for entry in fields.values()):
                raise ValueError(f"Incomplete field index for {alias}")
        full = await server.call_tool("project_context", {"guide_for": group, "action": action})
        print(json.dumps(dict(guide=alias, first_ms=round(elapsed[0], 2),
                              median_ms=round(statistics.median(elapsed[1:]), 2),
                              index_chars=len(text), full_action_chars=len(full[0].text),
                              sha256=hashlib.sha256(text.encode()).hexdigest())))


def overview(video: Path, starts: list[float]) -> None:
    """Alternate serial and automatic decoding and require identical results."""
    for index, start in enumerate(starts):
        times = [start + i * 1.67 for i in range(18)]
        results = {}
        elapsed = {}
        for threads in ((2, 0) if index % 2 == 0 else (0, 2)):
            token = review_decoder_threads.set(threads)
            try:
                before = time.perf_counter()
                results[threads] = inspect_frames(video, times)
                elapsed[threads] = round(time.perf_counter() - before, 4)
            finally:
                review_decoder_threads.reset(token)
        if results[0] != results[2]:
            raise ValueError(f"Overview changed at {start}s")
        print(json.dumps(dict(start=start, serial_s=elapsed[2], auto_s=elapsed[0])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--starts", nargs="+", type=float, default=[0.0])
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Choose at least one repeat.")
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(guides(Path(folder), args.repeats))
    if args.video:
        overview(args.video, args.starts)
