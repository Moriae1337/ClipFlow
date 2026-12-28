"""Compare looking at a render in a second turn with asking for the same look in the render call.

Run `python -m benchmarks.render_check` in a checkout with FFmpeg. It renders a synthetic project through the real
MCP server, without model calls or network access. It counts calls and reply sizes, not tokens or money: an agent
still decides whether to ask for `check`.
"""

import asyncio
import hashlib
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from clipflow.agent.jobs import EditJobs
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace

CHECK = {"frames": [0.5, 1.5, 2.5], "sync": [[0.75, 1.25]], "measure": [[0, 3]]}


def make_project(folder: Path) -> None:
    """Write three seconds of footage with sound and a project of three cuts."""
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=4",
        "-f", "lavfi", "-i", "sine=f=440:d=4", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac",
        str(folder / "media.mp4"),
    ], check=True)
    clips = [dict(asset_path="media.mp4", source_start=i, source_end=i + 1, timeline_start=i, timeline_end=i + 1)
             for i in range(3)]
    plan = dict(width=640, height=360, fps=24, edit=dict(music_path="media.mp4", music_start=0, music_end=3, clips=clips))
    (folder / "project.json").write_text(json.dumps(plan), encoding="utf-8")


def compare(folder: Path, repeats: int = 1) -> dict:
    """Render the same project both ways and require the same pictures and sound.

    Returns:
        Agent turns, calls, text characters, media parts and seconds of each way.
    """
    server = create_server(EditJobs(Workspace(folder)))

    def call(tool, action, **options):
        return asyncio.run(server.call_tool(tool, dict(action=action, options=options)))

    def summary(turns, replies, seconds):
        parts = [part for reply in replies for part in reply]
        media = [part.data for part in parts if part.type in ("image", "audio")]
        return dict(turns=turns, calls=len(replies), text_chars=sum(len(p.text) for p in parts if p.type == "text"),
                    media=len(media), seconds=round(seconds, 4)), sorted(hashlib.sha256(m.encode()).hexdigest() for m in media)

    # Fill the picture cache and give the one-time guidance first, so both ways start equal.
    call("export_edit", "project", plan="project.json", render=True)
    call("review_edit", "frames", video="media.mp4", timestamps=[0])
    def separate():
        clock = time.perf_counter()
        first = call("export_edit", "project", plan="project.json", render=True)
        video = json.loads(first[0].text)["output"]
        # An agent can send these three together, but only after it has read the path of the render.
        looks = [call("review_edit", "frames", video=video, timestamps=CHECK["frames"]),
                 call("review_edit", "sync", video=video, ranges=CHECK["sync"]),
                 call("review_edit", "measure", path=video, ranges=CHECK["measure"])]
        return summary(2, [first, *looks], time.perf_counter() - clock)

    def combined():
        clock = time.perf_counter()
        return summary(1, [call("export_edit", "project", plan="project.json", render=True, check=CHECK)],
                             time.perf_counter() - clock)

    times = [[], []]
    for i in range(repeats):
        pair = (separate, combined) if i % 2 == 0 else (combined, separate)
        results = {run: run() for run in pair}
        before, seen = results[separate]
        after, now = results[combined]
        if not seen or seen != now:
            raise ValueError("The two ways returned different evidence")
        for series, report in zip(times, (before, after)):
            series.append(report["seconds"])
    for series, report in zip(times, (before, after)):
        report["seconds"] = round(statistics.median(series), 3)
    return dict(before=before, after=after, evidence="identical", pairs=repeats)


def mask_guides(folder: Path) -> dict:
    """Compare MCP text sizes for the mask field index and the corresponding full schemas."""
    server = create_server(EditJobs(Workspace(folder)))

    def guide(**args):
        return asyncio.run(server.call_tool("project_context", args))[0].text

    guide(guides=["compose_layers.segment"])
    index = guide(guides=["@masks"])
    actions = sorted({key.split(".")[1] for key in json.loads(index)["guides"]})
    full = [guide(guide_for="compose_layers", action=action) for action in actions]
    return dict(actions=actions, full_chars=sum(map(len, full)), index_chars=len(index))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        os.environ.update(CLIPFLOW_SETTINGS=str(Path(directory) / "settings.json"), CLIPFLOW_OPEN_LIVE="0",
                          CLIPFLOW_SKILLS="0")
        for key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR"):
            os.environ.pop(key, None)
        make_project(Path(directory))
        result = compare(Path(directory), repeats=4)
        print(json.dumps(dict(result, masks=mask_guides(Path(directory))), indent=1))
