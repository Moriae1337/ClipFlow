"""Check numerical color inspection, stream timing and MCP workspace boundaries."""
import json
import shutil
import subprocess
from fractions import Fraction

import numpy as np
import pytest

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.application.sources import color


@pytest.mark.parametrize("times", [[], [0.0] * 17, [-0.1], [float("nan")], [float("inf")]])
def test_times_checked_before_probe(tmp_path, times):
    with pytest.raises(ValueError, match="timestamps"):
        color.analyze_color(tmp_path / "missing.mp4", times)


@pytest.mark.parametrize("count", [0, 9, True, 1.5])
def test_palette_size_checked_before_probe(tmp_path, count):
    with pytest.raises(ValueError, match="colors"):
        color.analyze_color(tmp_path / "missing.mp4", [0], count)


def test_read_stays_in_workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    video = tmp_path / "outside.mp4"
    video.touch()
    jobs = EditJobs(Workspace(root))
    try:
        with pytest.raises(ValueError, match="inside the configured workspace"):
            jobs.analyze_color(str(video), [0.0])
    finally:
        jobs.close()


@pytest.mark.parametrize("fmt,depth", [("rgb24", 8), ("yuv420p", 10)])
def test_unsupported_stream(tmp_path, monkeypatch, fmt, depth):
    monkeypatch.setattr(color, "probe_color_metadata", lambda path: {"pixel_format": fmt, "bit_depth": depth})
    with pytest.raises(ValueError, match="yuv420p"):
        color.analyze_color(tmp_path / "sample.mp4", [0.0])


@pytest.mark.parametrize("depth", [8, 10])
def test_missing_range_preserves_native_codes(tmp_path, monkeypatch, depth):
    meta = {"stream_index": 2, "pixel_format": "yuv420p" if depth == 8 else "yuv420p10le",
            "bit_depth": None, "color_range": None}
    monkeypatch.setattr(color, "probe_color_metadata", lambda path: meta)
    monkeypatch.setattr(color, "_clock", lambda path, index: (20, Fraction(1, 100)))
    raw = np.array([16, 16, 235, 235, 128, 128], dtype="u1" if depth == 8 else "<u2")
    raw = (raw * (1 << (depth - 8))).tobytes()
    calls = []

    def decode(video, tags, target, tick):
        calls.append(target)
        return raw, target, 2, 2

    monkeypatch.setattr(color, "_decode", decode)
    result = color.analyze_color(tmp_path / "sample.mp4", [0.1, 0.1])
    assert calls == [30]
    assert result["warnings"] and result["metadata"]["bit_depth"] is None
    row = result["frames"][0]
    assert row["luma"]["codes"]["min"] == 16 << (depth - 8)
    assert row["chroma"]["codes"]["mean"] == 0
    assert row["luma"]["nominal_pct"] is row["rgb"] is row["palette"] is None


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_mcp_reads_irregular_times_from_generated_preview(tmp_path):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    video = tmp_path / "sample.mkv"
    video.with_suffix(".edit_plan.json").write_text("{}", encoding="utf8")
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:size=32x24:rate=10:duration=0.4",
        "-vf", r"select=not(eq(n\,1)),setpts=PTS+5,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        "-fps_mode", "passthrough", "-c:v", "ffv1",
        str(video),
    ], check=True)
    times = [0.1, 0.0, 0.1, 0.3]
    jobs = EditJobs(Workspace(tmp_path))

    async def call():
        server = create_server(jobs)
        reply = await server.call_tool("analyze_color", {"video": video.name, "timestamps": times})
        parts = reply[0] if isinstance(reply, tuple) else reply
        assert [part.type for part in parts] == ["text"]
        return json.loads(parts[0].text)

    try:
        result = anyio.run(call)
        with pytest.raises(ValueError, match="No frame"):
            jobs.analyze_color(video.name, [0.5])
    finally:
        jobs.close()
    assert not (tmp_path / ".clipflow-library").exists()
    assert not result["warnings"]
    frames = result["frames"]
    assert [row["requested_seconds"] for row in frames] == times
    assert [row["sampled_seconds"] for row in frames] == [0.2, 0.0, 0.2, 0.3]
    assert frames[0] == frames[2]
    assert frames[0]["rgb"]["R"]["mean"] > 200
    assert frames[0]["palette"][0]["share_pct"] == 100
