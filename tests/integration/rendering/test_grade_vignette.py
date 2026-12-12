"""Check vignette geometry, frame reuse and placement."""
import shutil
import subprocess

import numpy as np
import pytest

from clipflow.rendering.glow import Glow
from clipflow.rendering.grade import _vignette_filter, render_grade_preview, validate_grade
from clipflow.rendering.grain import FilmGrain
from clipflow.rendering.vignette import Vignette


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Requires local FFmpeg")
@pytest.mark.parametrize("shape", ["ellipse", "circle"])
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

    monkeypatch.setattr("clipflow.rendering.grade.subprocess.run", capture)
    for i, effect in enumerate((None, Vignette(intensity=0), Vignette())):
        render_grade_preview(tmp_path / "in.mp4", tmp_path / f"{i}.mp4", stream_index=0,
                             color_range="tv", start=0, end=1, gradient=None, mix=0,
                             glow=Glow(hue=0), grain=FilmGrain(), vignette=effect)
    assert graphs[0] == graphs[1]
    assert "geq=" not in graphs[0]
    assert graphs[2].index("glow.cube") < graphs[2].index("geq=") < graphs[2].index("noise=")


@pytest.mark.parametrize("bad", [
    {"center_x": -0.1}, {"center_y": 1.1}, {"radius": -1}, {"shape": "square"},
    {"feather": 0}, {"intensity": float("nan")}, {"intensity": 1.1}, {"typo": 1},
])
def test_invalid_vignette(bad):
    with pytest.raises(ValueError):
        Vignette.model_validate(bad)
