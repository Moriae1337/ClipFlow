"""Test mixed MCP snapshots, review and rendering on a small workspace."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")
import anyio
from mcp.server.fastmcp.exceptions import ToolError

from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.tools import create_server


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Requires FFmpeg")
def test_mixed_program(tmp_path):
    server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))
    for source, name, count in [
        ("testsrc2=s=64x48:r=30000/1001", "sample.mkv", 5),
        ("color=red:s=16x16", "map.png", 1),
    ]:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                source,
                "-frames:v",
                str(count),
                str(tmp_path / name),
            ],
            check=True,
        )

    async def run():
        async def call(tool, **args):
            return (await server.call_tool(tool, args))[1]

        disp = dict(kind="displacement_map", asset_path="map.png", amount_x=0.12, amount_y=0)
        plan = dict(
            video="sample.mkv",
            program=dict(
                frames=4,
                rate=dict(numerator=30000, denominator=1001),
                steps=[dict(effects=[disp]), dict(id="one", kind="invert", start=1, end=2)],
            ),
        )
        initial = await call("save_effect_program", plan=plan)
        path = initial["path"]
        original = Path(path).read_bytes()
        state = await call("inspect_animation", path=path, frames=[0, 1, 3])
        assert [row["active"] for row in state["samples"]] == [
            ["stack:0:0"],
            ["stack:0:0", "one"],
            ["stack:0:0"],
        ]
        result = await call("review_animation", path=path, frames=[0, 1, 3], omit=["one", "stack:0:0"])
        assert [row["ablations"][0]["mean_abs_change"] > 0 for row in result["frames"]] == [
            False,
            True,
            False,
        ]
        assert result["frames"][1]["ablations"][1]["mean_abs_change"] > 0
        with pytest.raises(ToolError, match="Revision mismatch"):
            await call("save_effect_program", plan=plan, path=path, revision="bad")
        plan["program"]["steps"].append(dict(id="repeat", kind="echo", params=dict(delay=2)))
        timed = await call("save_effect_program", plan=plan)
        single = await call("review_animation", path=timed["path"], frames=[3], omit=["one"])
        batch = await call("review_animation", path=timed["path"], frames=[3, 1, 0], omit=["one"])
        assert single["frames"][0] == batch["frames"][-1]
        assert single["frames"][0]["ablations"][0]["mean_abs_change"] > 0
        disp["asset_path"] = "../map.png"
        with pytest.raises(ToolError, match="workspace"):
            await call("save_effect_program", plan=plan)
        changed = state["plan"]
        changed["program"]["steps"][1]["mix"] = 0.4
        revised = await call("save_effect_program", plan=changed, path=path, revision=state["revision"])
        assert revised["revision"] != initial["revision"] and Path(path).read_bytes() == original
        preview = await call("preview_animation", path=revised["path"])
        assert preview["frames"] == 4 and preview["fps"] == "30000/1001"
        assert preview["revision"] == revised["revision"]
        assert Path(preview["video"]).is_file()
        assert not any(t["supported"] for t in (await call("check_animation", path=path))["targets"])

    anyio.run(run)
