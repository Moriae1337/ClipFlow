import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mcp")
import anyio

from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.tools import create_server


def test_roundtrip(tmp_path):
    (tmp_path / "in.mp4").touch()
    server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))

    async def run():
        async def call(tool, **kwargs):
            _, value = await server.call_tool(tool, kwargs)
            return value

        sample = await call("animation_catalog")
        assert "rgb_split" in sample["effects"]
        initial = await call("create_animation", plan={**sample["example"], "video": "in.mp4"})
        old = Path(initial["path"]).read_bytes()
        state = await call("inspect_animation", path=initial["path"], frames=[14, 15, 16])
        assert [len(v["active"]) for v in state["samples"]] == [0, 1, 0]
        before = set(tmp_path.rglob("*.animation.json"))
        from mcp.server.fastmcp.exceptions import ToolError

        for kwargs in [{"revision": "stale", "changes": [{"id": "hit", "op": "remove"}]},
                       {"revision": initial["revision"], "changes": [
                           {"id": "hit", "op": "remove"}, {"id": "absent", "op": "remove"}]}]:
            with pytest.raises(ToolError):
                await call("revise_animation", path=initial["path"], **kwargs)
        assert before == set(tmp_path.rglob("*.animation.json"))
        changed = await call("revise_animation", path=initial["path"], revision=state["revision"],
                             changes=[{"id": "hit", "op": "update", "fields": {"mix": .4}}])
        assert changed["parent"] == state["revision"] != changed["revision"]
        assert Path(initial["path"]).read_bytes() == old
        assert json.loads(Path(changed["path"]).read_bytes())["effects"][0]["mix"] == .4
        with pytest.raises(ToolError, match="workspace"):
            await call("inspect_animation", path="../bad.animation.json")

    anyio.run(run)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg")
@pytest.mark.parametrize("rate,audio", [(30, True), (30000, False)])
def test_preview(tmp_path, rate, audio):
    fps = f"{rate}/1001" if rate == 30000 else str(rate)
    source = tmp_path / "synthetic.mkv"
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "pcm_s16le"] if audio else []
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=0x222222:s=64x48:r={fps}:d=1",
                    *tone, "-c:v", "ffv1", str(source)], check=True)
    server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))

    async def run():
        data = {"video": source.name, "frames": 12, "source_start": .1,
                "rate": {"numerator": rate, "denominator": 1001 if rate == 30000 else 1},
                "effects": [{"id": "pulse", "kind": "invert", "start": 5, "end": 6}]}
        _, saved = await server.call_tool("create_animation", {"plan": data})
        _, checks = await server.call_tool("check_animation", {"path": saved["path"]})
        assert {r["target"] for r in checks["targets"] if r["supported"]} == {
            "preview", "after_effects", "otio", "fusion"}
        _, bundle = await server.call_tool("package_animation", {
            "path": saved["path"], "revision": saved["revision"], "target": "fusion", "allow_approximation": True})
        group = (Path(bundle["directory"]) / "animation.setting").read_text()
        assert "[5] = {1, Flags" in group and "[6] = {0, Flags" in group
        _, export = await server.call_tool("export_animation", {"path": saved["path"], "target": "otio"})
        _, imported = await server.call_tool("import_animation", {"path": export["artifact"]})
        assert imported["revision"] == saved["revision"]
        assert len(json.loads(Path(export["artifact"]).read_bytes())["tracks"]["children"]) == 1 + audio
        _, preview = await server.call_tool("preview_animation", {"path": saved["path"]})
        assert preview["revision"] == saved["revision"]
        assert Path(preview["path"]).read_bytes() == Path(saved["path"]).read_bytes()
        video = preview["video"]
        streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json",
                                                       video]))["streams"]
        assert any(s["codec_type"] == "audio" for s in streams) == audio
        assert streams[0]["avg_frame_rate"] == ("30/1" if rate == 30 else fps)
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", video, "-pix_fmt", "gray",
                                       "-f", "rawvideo", "pipe:1"])
        values = np.frombuffer(raw, dtype=np.uint8).reshape(12, 48, 64).mean(axis=(1, 2))
        print(fps, values.tolist())
        assert np.flatnonzero(values > 128).tolist() == [5]
        assert max(abs(values - np.array([221 if i == 5 else 34 for i in range(12)]))) <= 4
        _, updated = await server.call_tool("revise_animation", {
            "path": saved["path"], "revision": saved["revision"],
            "changes": [{"op": "add", "id": "white", "fields": {"kind": "flash", "start": 5, "end": 6}}]})
        review = {"path": updated["path"], "frames": [4, 5, 6], "omit": ["white"]}
        _, metrics = await server.call_tool("review_animation", review)
        assert [row["ablations"][0]["white_delta_pp"] for row in metrics["frames"]] == [0, 100, 0]
        _, fixed = await server.call_tool("revise_animation", {
            "path": updated["path"], "revision": metrics["revision"], "changes": metrics["suggested_bypass"]})
        _, after = await server.call_tool("review_animation", {"path": fixed["path"], "frames": [5]})
        assert after["frames"][0]["processed"] == metrics["frames"][1]["ablations"][0]["metrics"]
        from mcp.server.fastmcp.exceptions import ToolError

        for bad in ({"omit": ["unknown"]}, {"frames": [4, 4]}):
            with pytest.raises(ToolError):
                await server.call_tool("review_animation", {**review, **bad})

    anyio.run(run)
