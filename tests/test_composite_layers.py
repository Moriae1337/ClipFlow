"""Exercise composition through the workspace boundary with real FFmpeg files."""

import subprocess
from pathlib import Path

import pytest

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.rendering.composition import CompositeLayer


def make(path, color, *, audio=False, size="160x90", rate=10):
    inputs = ["-f", "lavfi", "-i", f"color={color}:s={size}:r={rate}:d=1,format=argb"]
    if audio:
        inputs.extend(["-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac"])
    codec = ["-c:v", "qtrle"] if path.suffix == ".mov" else ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    subprocess.run(["ffmpeg", "-nostdin", "-n", "-v", "error", *inputs, *codec, str(path)], check=True)


@pytest.fixture
def jobs(tmp_path):
    service = EditJobs(Workspace(tmp_path))
    try:
        yield service
    finally:
        service.close()


def center(video: Path) -> tuple:
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-vf", "select=eq(n\\,1)",
        "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    offset = (45 * 160 + 80) * 3
    return tuple(raw[offset:offset + 3])


def audio_hash(path):
    return subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a", "-c:a", "copy",
        "-f", "hash", "-hash", "sha256", "-",
    ])


@pytest.mark.parametrize("opacity", [True, "0.5", -0.1, 1.1, float("inf"), float("nan")])
def test_invalid_opacity(opacity):
    with pytest.raises(ValueError):
        CompositeLayer(path="title.mov", opacity=opacity)


def test_partial_alpha_scaled_once_on_silent_base(tmp_path, jobs):
    make(tmp_path / "base.mp4", "black")
    make(tmp_path / "half.mov", "white@0.5")
    for opacity, expected in [(0, 0), (0.5, 64), (1, 127)]:
        item = CompositeLayer(path="half.mov", opacity=opacity)
        result = jobs.composite_layers("base.mp4", [item])
        assert result["layers_applied"] == 1 and not result["has_audio"]
        pixel = center(tmp_path / result["output"])
        print(opacity, pixel)
        assert pixel == pytest.approx((expected,) * 3, abs=5)


def test_order_and_audio_survive_new_export(tmp_path, jobs):
    source = tmp_path / "base.mp4"
    make(source, "white", audio=True)
    make(tmp_path / "dark.mov", "black")
    make(tmp_path / "light.mov", "white")
    dark = CompositeLayer(path="dark.mov")
    light = CompositeLayer(path="light.mov", opacity=0.5)
    a = jobs.composite_layers("base.mp4", [dark, light])
    b = jobs.composite_layers("base.mp4", [light, dark])
    first, second = tmp_path / a["output"], tmp_path / b["output"]
    assert first != second and a["layers_applied"] == 2
    assert center(first) == pytest.approx((128, 128, 128), abs=5)
    assert center(second) == pytest.approx((0, 0, 0), abs=5)
    assert audio_hash(first) == audio_hash(second) == audio_hash(source)


def test_no_publication_on_validation_or_render_failure(tmp_path, jobs, monkeypatch):
    make(tmp_path / "base.mp4", "blue")
    make(tmp_path / "valid.mov", "black@0.2")
    make(tmp_path / "wrong.mov", "white", rate=5)
    valid = CompositeLayer(path="valid.mov")
    with pytest.raises(ValueError, match="at least one"):
        jobs.composite_layers("base.mp4", [])
    for path, reason in [("../bad.mov", "inside"), ("wrong.mov", "frame count"), ("base.mp4", "qtrle")]:
        with pytest.raises(ValueError, match=f"Layer 2.*{reason}"):
            jobs.composite_layers("base.mp4", [valid, CompositeLayer(path=path)])

    def fail(base, layers, color, target):
        target.write_bytes(b"partial")
        raise RuntimeError("encoder failed")

    monkeypatch.setattr("clipflow.rendering.composition.render_composite", fail)
    with pytest.raises(RuntimeError, match="encoder failed"):
        jobs.composite_layers("base.mp4", [valid])
    assert not list((tmp_path / "output").rglob("*.mp4"))
