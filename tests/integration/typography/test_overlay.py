import json
import subprocess

import numpy as np
import pytest

from clipflow.rendering.overlay import build_overlay_filter, render_overlay


def test_ass_preserves_original_timeline():
    graph = build_overlay_filter("ass", start=14)

    assert "settb=" not in graph
    assert "PTS+14.000000000/TB" in graph
    assert "ass=overlay.ass" in graph
    assert "PTS-14.000000000/TB" in graph


def test_png_uses_second_input():
    graph = build_overlay_filter("png")

    assert "[0:v:0][1:v:0]overlay" in graph


def test_resize_after_overlay():
    graph = build_overlay_filter("png", height=540)

    assert graph.endswith(",scale=-2:540[outv]")


@pytest.mark.parametrize("height", [0, -2, 541])
def test_invalid_height(height):
    with pytest.raises(ValueError):
        build_overlay_filter("ass", height=height)


@pytest.mark.parametrize("start", [-1, float("nan"), float("inf")])
def test_invalid_start(start):
    with pytest.raises(ValueError):
        build_overlay_filter("ass", start=start)


def test_unsupported_overlay():
    with pytest.raises(ValueError):
        build_overlay_filter("unknown")


def _video(path, *, audio=False):
    inputs = ["-f", "lavfi", "-i", "color=black:s=160x90:r=10"]
    if audio:
        inputs += ["-f", "lavfi", "-i", "sine=frequency=440"]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-n", *inputs, "-t", "18" if audio else "1", str(path)],
        check=True,
    )
    return path


def _inspect(path):
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path),
    ]))["streams"]
    pixels = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    video = streams[0]
    frames = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, video["height"], video["width"], 3)
    return streams, frames


def test_ass_excerpt_uses_video_clock_and_keeps_audio(tmp_path):
    video = _video(tmp_path / "source video.mp4", audio=True)
    overlay = tmp_path / "agent's title [01].ass"
    # A timed rectangle tests the ASS clock without relying on a particular installed font.
    overlay.write_text(
        r"""[Script Info]
ScriptType: v4.00+
PlayResX: 160
PlayResY: 90

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:15.00,0:00:16.00,Default,,0,0,0,,{\an7\pos(0,0)\bord0\shad0\1c&HFFFFFF&\p1}m 0 0 l 160 0 160 90 0 90
""",
        encoding="utf-8",
    )
    output = tmp_path / "new renders" / "preview.mp4"
    result = render_overlay(video, overlay, output, start=14, end=17, height=54)
    assert result == output.resolve()
    assert list(output.parent.iterdir()) == [output]
    streams, frames = _inspect(result)
    assert [s["codec_type"] for s in streams] == ["video", "audio"]
    assert float(streams[1]["duration"]) == pytest.approx(3, abs=0.05)
    assert frames.shape == (30, 54, 96, 3)
    assert np.flatnonzero(frames[:, 27, 48, 0] > 128).tolist() == list(range(10, 20))


def test_png_is_centered_and_persists_on_silent_video(tmp_path):
    video = _video(tmp_path / "silent.mp4")
    overlay = tmp_path / "half red.png"
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i",
        "color=red@0.5:s=32x20,format=rgba", "-frames:v", "1", str(overlay),
    ], check=True)
    result = render_overlay(video, overlay, tmp_path / "preview.mp4")
    streams, frames = _inspect(result)
    assert len(streams) == 1
    assert frames.shape == (10, 90, 160, 3)
    np.testing.assert_allclose(frames[:, 45, 80, 0], 128, atol=8)
    assert frames[:, 45, 80, 1:].max() < 8
    assert frames[:, 0, 0].max() < 8


def test_existing_output_is_untouched(tmp_path):
    output = tmp_path / "existing.mp4"
    output.write_bytes(b"existing")
    overlay = tmp_path / "overlay.png"
    overlay.touch()
    with pytest.raises(FileExistsError):
        render_overlay(output, overlay, output)
    assert output.read_bytes() == b"existing"


@pytest.mark.parametrize("missing", ["video.mp4", "text.ass"])
def test_missing_input(tmp_path, missing):
    for name in ("video.mp4", "text.ass"):
        if name != missing:
            (tmp_path / name).touch()
    with pytest.raises(FileNotFoundError):
        render_overlay(tmp_path / "video.mp4", tmp_path / "text.ass", tmp_path / "output.mp4")


@pytest.mark.parametrize("end", [1, 2, float("nan"), float("inf")])
def test_invalid_overlay_end(tmp_path, end):
    video, overlay = tmp_path / "video.mp4", tmp_path / "text.ass"
    video.touch()
    overlay.touch()
    with pytest.raises(ValueError, match="Invalid preview end"):
        render_overlay(video, overlay, tmp_path / "output.mp4", start=2, end=end)


def test_ffmpeg_failure_cleans_work_directory(tmp_path):
    video = _video(tmp_path / "silent.mp4")
    overlay = tmp_path / "invalid.ass"
    overlay.write_text("broken", encoding="utf-8")
    output = tmp_path / "renders" / "preview.mp4"
    with pytest.raises(RuntimeError):
        render_overlay(video, overlay, output)
    assert not list(output.parent.iterdir())

def test_straight_alpha_retains_black_color_and_timing(tmp_path):
    video = _video(tmp_path / "source.mp4", audio=True)
    script = tmp_path / "agent's [layer].ass"
    script.write_text(
        r"""[Script Info]
ScriptType: v4.00+
PlayResX: 160
PlayResY: 90
YCbCr Matrix: TV.709

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.20,0:00:00.60,Default,,0,0,0,,{\an7\pos(10,15)\bord0\shad0\1c&H0000FF&\1a&H80&\p1}m 0 0 l 40 0 40 20 0 20
Dialogue: 0,0:00:00.20,0:00:00.60,Default,,0,0,0,,{\an7\pos(65,15)\bord0\shad0\1c&H000000&\p1}m 0 0 l 40 0 40 20 0 20
""", encoding="utf-8-sig",
    )
    original = script.read_bytes()
    layer = render_overlay(video, script, tmp_path / "layer.mov", transparent=True)
    streams, _ = _inspect(layer)
    assert len(streams) == 1 and streams[0]["codec_name"] == "qtrle"
    assert streams[0]["pix_fmt"] == "argb"
    pixels = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(layer), "-f", "rawvideo", "-pix_fmt", "rgba", "-",
    ])
    frames = np.frombuffer(pixels, np.uint8).reshape(-1, 90, 160, 4)
    assert len(frames) == 180
    assert np.flatnonzero(frames[:, :, :, 3].max(axis=(1, 2))).tolist() == [2, 3, 4, 5]
    np.testing.assert_allclose(frames[3, 22, 20], [255, 0, 0, 127], atol=2)
    np.testing.assert_array_equal(frames[3, 22, 80], [0, 0, 0, 255])
    assert frames[3, 0, 0, 3] == 0
    assert script.read_bytes() == original
    with pytest.raises(FileExistsError):
        render_overlay(video, script, layer, transparent=True)


def test_layer_requires_mov_and_full_size(tmp_path):
    source = tmp_path / "v.mp4"
    asset = tmp_path / "title.ass"
    source.touch()
    asset.touch()
    with pytest.raises(ValueError, match="MOV"):
        render_overlay(source, asset, tmp_path / "new.mp4", transparent=True)
    with pytest.raises(ValueError, match="full video"):
        render_overlay(source, asset, tmp_path / "layer.mov", height=540, transparent=True)
