"""Check the light and texture looks of a grade."""

import shutil
import subprocess

import numpy as np
import pytest

from clipflow.picture.rendering.grade import (
    Bloom,
    FilmGrain,
    Glow,
    Vignette,
    _bloom_filter,
    _grain_filter,
    _vignette_filter,
    render_grade_preview,
    validate_grade,
)


@pytest.mark.parametrize("mode,ffmpeg", [("add", "addition")])
def test_standalone_filter(tmp_path, mode, ffmpeg):
    bloom = Bloom(radius=24, intensity=0.6, blend_mode=mode)
    validate_grade(None, 0.65, bloom=bloom)
    graph = _bloom_filter(tmp_path, bloom)
    assert "gblur=sigma=24" in graph
    assert f"blend=all_mode={ffmpeg}:all_opacity=0.6" in graph
    assert (tmp_path / "bloom.cube").is_file()


def test_bloom_follows_grade_and_zero_is_bypass(tmp_path, monkeypatch):
    graphs = []

    def capture(cmd, cwd, **kwargs):
        graphs.append(cmd[cmd.index("-vf") + 1])
        (cwd / "preview.mp4").touch()

    monkeypatch.setattr("subprocess.run", capture)
    for i, effect in enumerate((None, Bloom(intensity=0), Bloom())):
        render_grade_preview(tmp_path / "in.mp4", tmp_path / f"{i}.mp4", stream_index=0,
                             color_range="tv", start=0, end=1, gradient=None, mix=0,
                             curves={"master": [[0, 0], [1, 1]]}, bloom=effect)
    assert graphs[0] == graphs[1]
    assert "bloom.cube" not in graphs[1]
    assert graphs[2].index("grade.cube") < graphs[2].index("bloom.cube") < graphs[2].index("blend=")


def test_source_split_precedes_grade_and_bloom(tmp_path, monkeypatch):
    graphs = []

    def capture(cmd, cwd, **kwargs):
        graphs.append(cmd[cmd.index("-vf") + 1])
        (cwd / "preview.mp4").touch()

    monkeypatch.setattr("subprocess.run", capture)
    for i, effect in enumerate((None, Glow(hue=0, intensity=0), Glow(hue=0))):
        render_grade_preview(tmp_path / "in.mp4", tmp_path / f"{i}.mp4", stream_index=0,
                             color_range="tv", start=0, end=1, gradient=["#000000", "#0000FF"],
                             mix=1, bloom=Bloom(), glow=effect)
    assert graphs[0] == graphs[1]
    graph = graphs[2]
    assert graph.index("split=2[glow_input]") < graph.index("grade.cube") < graph.index("bloom.cube")
    assert "[glow_light]lut3d=glow.cube" in graph
    assert graph.index("[bloom_halo]blend=") < graph.index("[glow_halo]blend=")


def test_grain_alone_and_color_channels():
    grain = FilmGrain(size=3, monochrome=False, seed=2147483647)
    validate_grade(None, 0.65, grain=grain)
    graph = _grain_filter(grain)
    assert "alls=72:allf=t:all_seed=2147483647" in graph
    assert "gblur=sigma=1.0" in graph
    fine = _grain_filter(FilmGrain())
    assert "gblur" not in fine and "c0s=72:c0f=t" in fine
    assert "c1='x':c2='x'" in fine


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Requires local FFmpeg")
@pytest.mark.parametrize("shape", ["circle"])
def test_flat_rgb_matches_spatial_falloff(shape):
    effect = Vignette(shape=shape, center_x=0.68, center_y=0.37)
    validate_grade(None, 0, vignette=effect)
    frames = np.full((3, 3, 90, 160), 0.8, dtype=np.float32)
    frames[1] *= 0.5
    frames[2, 0] *= 0.25
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-s", "160x90", "-pix_fmt", "gbrpf32le",
        "-i", "-", "-vf", _vignette_filter(effect), "-f", "rawvideo", "-",
    ], input=frames.tobytes(), timeout=15)
    y, x = np.indices((90, 160)) + 0.5
    distance = np.hypot((x - 0.68 * 160) / (80 if shape == "ellipse" else 45), (y - 0.37 * 90) / 45)
    t = np.clip((distance - 0.45) / 0.8, 0, 1)
    expected = frames * (1 - 0.45 * t**2 * (3 - 2 * t))
    np.testing.assert_allclose(np.frombuffer(data, np.float32).reshape(frames.shape), expected, atol=1e-6)


def test_vignette_order_and_bypass(tmp_path, monkeypatch):
    graphs = []

    def capture(cmd, cwd, **kwargs):
        graphs.append(cmd[cmd.index("-vf") + 1])
        (cwd / "preview.mp4").touch()

    monkeypatch.setattr("subprocess.run", capture)
    for i, effect in enumerate((None, Vignette(intensity=0), Vignette())):
        render_grade_preview(tmp_path / "in.mp4", tmp_path / f"{i}.mp4", stream_index=0,
                             color_range="tv", start=0, end=1, gradient=None, mix=0,
                             glow=Glow(hue=0), grain=FilmGrain(), vignette=effect)
    assert graphs[0] == graphs[1]
    assert "geq=" not in graphs[0]
    assert graphs[2].index("glow.cube") < graphs[2].index("geq=") < graphs[2].index("noise=")
