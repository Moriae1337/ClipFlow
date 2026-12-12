"""Check workspace overlay previews and frame inspection through MCP."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace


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


def test_stdio_png_preview_feeds_frame_inspection(workspace):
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
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("preview_overlay", {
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
            frames = await session.call_tool("inspect_frames", {"video": str(path), "timestamps": [0, 0.5]})
            assert not frames.isError, frames.content
            assert json.loads(frames.content[0].text)["frame_indices"] == [0, 5]
            assert frames.content[2].mimeType == "image/jpeg"

    anyio.run(check)
