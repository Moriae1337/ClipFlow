"""Check workspace overlay previews, final exports and frame inspection through MCP."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from tests.helpers.paths import PROJECT_ROOT


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i",
        "color=black:s=160x90:r=10:d=1", str(root / "silent.mp4"),
    ], check=True)
    (root / "silent.edit_plan.json").write_text("{}", encoding="utf-8")
    (root / "title.ass").write_text(
        """[Script Info]
ScriptType: v4.00+
PlayResX: 160
PlayResY: 90

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.50,0:00:00.90,Default,,0,0,0,,Title
""", encoding="utf-8",
    )
    return Workspace(root)


@pytest.fixture
def jobs(workspace):
    service = EditJobs(workspace)
    try:
        yield service
    finally:
        service.close()


@pytest.mark.parametrize("start,end", [(-0.1, 1), (0, 1.1), (0.5, 0.5), (0.7, 0.1), (0, float("nan"))])
def test_invalid_range_creates_no_preview(jobs, workspace, start, end):
    with pytest.raises(ValueError, match="outside video duration"):
        jobs.preview_overlay("silent.mp4", "title.ass", start, end)
    assert not list(workspace.root.glob("output/mcp/overlay-*"))


def test_overlay_paths_are_scoped(jobs, workspace):
    (workspace.root.parent / "outside.png").touch()
    with pytest.raises(ValueError, match="inside the configured workspace"):
        jobs.preview_overlay("silent.mp4", "../outside.png", 0, 1)
    with pytest.raises(ValueError, match="supported media"):
        jobs.preview_overlay("silent.mp4", "silent.mp4", 0, 1)
    with pytest.raises(FileNotFoundError):
        jobs.preview_overlay("silent.mp4", "missing.ass", 0, 1)
    with pytest.raises(ValueError, match="inside the configured workspace"):
        jobs.render_overlay("silent.mp4", "../outside.png")
    with pytest.raises(ValueError, match="inside the configured workspace"):
        jobs.render_overlay("../outside.mp4", "title.ass")
    with pytest.raises(ValueError, match="supported media"):
        jobs.render_overlay("silent.mp4", "silent.mp4")
    assert not list(workspace.root.glob("output/mcp/overlay-*"))


def test_repeated_ass_previews_preserve_previous_render(jobs, workspace):
    first = jobs.preview_overlay("silent.mp4", "title.ass", 0.2, 1)
    path = workspace.root / first["preview"]
    assert path.parent.parent == workspace.root / "output" / "mcp"
    original = path.read_bytes()
    assert original and first["height"] == 540
    second = jobs.preview_overlay("silent.mp4", "title.ass", 0.2, 1, height=54)
    assert first["preview"] != second["preview"]
    assert path.read_bytes() == original
    assert second["height"] == 54 and second["width"] == 96
    assert not (workspace.root / ".clipflow-library").exists()


def test_full_ass_export_keeps_input_and_previous_versions(jobs, workspace):
    root = workspace.root
    source = (root / "silent.mp4").read_bytes()
    preview = jobs.preview_overlay("silent.mp4", "title.ass", 0.3, 0.8, height=54)
    preview_path = root / preview["preview"]
    preview_bytes = preview_path.read_bytes()
    first = jobs.render_overlay("silent.mp4", "title.ass")
    path = root / first["output"]
    assert path.parent.parent == root / "output" / "mcp"
    assert path.name == "final.mp4"
    assert first["source_start"] == 0 and first["source_end"] == first["duration"] == 1
    assert (first["width"], first["height"]) == (160, 90)
    assert not first["has_audio"]
    original = path.read_bytes()
    second = jobs.render_overlay("silent.mp4", "title.ass")
    assert first["output"] != second["output"]
    assert original and path.read_bytes() == original
    assert preview_path.read_bytes() == preview_bytes
    assert (root / "silent.mp4").read_bytes() == source


def test_ass_diagnostics_only_report_rendered_text(jobs, workspace):
    asset = workspace.root / "title.ass"
    asset.write_text(
        asset.read_text(encoding="utf-8").replace(",,Title", r",,{\fnClipFlowAbsentFontXYZ}Title"),
        encoding="utf-8",
    )
    before = jobs.preview_overlay("silent.mp4", "title.ass", 0, 0.3)
    assert before["font_diagnostics"]["selections"] == []
    excerpt = jobs.preview_overlay("silent.mp4", "title.ass", 0.6, 0.9)
    final = jobs.render_overlay("silent.mp4", "title.ass")
    layer = jobs.render_overlay("silent.mp4", "title.ass", transparent=True)
    assert layer["alpha_mode"] == "straight" and layer["output"].endswith("layer.mov")
    for result in (excerpt, final, layer):
        rows = result["font_diagnostics"]["selections"]
        row = next(r for r in rows if r["font"] == "ClipFlowAbsentFontXYZ")
        assert row["selected_faces"]
        assert "possible_font_substitution" in row["warnings"]
    assert (workspace.root / final["output"]).is_file()


def test_stdio_png_preview_and_export_feed_frame_inspection(workspace):
    pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i",
        "color=red@0.5:s=32x20,format=rgba", "-frames:v", "1", str(workspace.root / "mark.png"),
    ], check=True)

    async def check():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "clipflow.interfaces.mcp_server", "--workspace", str(workspace.root)],
            cwd=str(PROJECT_ROOT),
        )
        async with stdio_client(params, errlog=errlog) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            async def call(action, options):
                tool = "review_edit" if action == "frames" else "compose_layers"
                return await session.call_tool(tool, {"action": action, "options": options})

            result = await call("sample", {
                "video": "silent.mp4", "overlay": "mark.png", "start": 0.4, "end": 1, "height": None,
            })
            assert not result.isError, result.content
            data = json.loads(result.content[0].text)
            path = Path(data.pop("preview"))
            assert not path.is_absolute() and (workspace.root / path).is_file()
            assert data == {
                "source_start": 0.4, "source_end": 1, "duration": 0.6,
                "width": 160, "height": 90, "fps": "10/1", "has_audio": False,
            }
            frames = await call("frames", {"video": str(path), "timestamps": [0, 0.5]})
            assert not frames.isError, frames.content
            assert json.loads(frames.content[0].text)["frame_indices"] == [0, 5]
            assert frames.content[2].mimeType == "image/jpeg"
            final = await call("encode", {"video": "silent.mp4", "overlay": "mark.png"})
            assert not final.isError, final.content
            export = json.loads(final.content[0].text)
            exported_path = Path(export.pop("output"))
            assert not exported_path.is_absolute() and (workspace.root / exported_path).is_file()
            assert export == {
                "source_start": 0.0, "source_end": 1, "duration": 1,
                "width": 160, "height": 90, "fps": "10/1", "has_audio": False,
            }
            review = await call("frames", {
                "video": str(exported_path), "timestamps": [0, 0.9],
            })
            assert not review.isError, review.content
            assert json.loads(review.content[0].text)["frame_indices"] == [0, 9]
            assert review.content[2].mimeType == "image/jpeg"

            request = {"video": "silent.mp4", "overlay": "mark.png"}
            plain = await call("encode", dict(request, transparent=False))
            assert not plain.isError
            previous = json.loads(plain.content[0].text)
            assert previous.pop("output") != str(exported_path)
            assert previous == export

            layer = await call("encode", dict(request, transparent=True))
            assert not layer.isError, layer.content
            info = json.loads(layer.content[0].text)
            mov = workspace.root / info.pop("output")
            assert mov.name == "layer.mov"
            assert info == dict(export, alpha_mode="straight", codec="qtrle")
            rgba = subprocess.check_output([
                "ffmpeg", "-nostdin", "-v", "error", "-i", str(mov), "-pix_fmt", "rgba", "-f", "rawvideo", "-",
            ])
            assert len(rgba) == 10 * 160 * 90 * 4
            assert rgba[:4] == bytes(4)
            center = (45 * 160 + 80) * 4
            assert rgba[center:center + 4] == bytes([255, 0, 0, 127])
            assert rgba[-160 * 90 * 4 + center + 3] == 127

    with (workspace.root / "server-stderr.log").open("w", encoding="utf-8") as errlog:
        anyio.run(check)
