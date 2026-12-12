"""Check grain settings and placement after the spatial effects."""
import shutil
import subprocess

import pytest

from clipflow.rendering.glow import Glow
from clipflow.rendering.grade import _grain_filter, render_grade_preview, validate_grade
from clipflow.rendering.grain import FilmGrain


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
def test_seed_controls_real_moving_texture():
    def render(seed):
        return subprocess.check_output([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=96x64,format=yuv420p",
            "-vf", _grain_filter(FilmGrain(seed=seed)), "-frames:v", "2", "-f", "rawvideo", "-",
        ], timeout=15)

    first = render(42)
    assert first == render(42)
    assert first != render(43)
    frame_size = 96 * 64 * 3 // 2
    assert len(first) == 2 * frame_size
    assert first[:frame_size] != first[frame_size:]


def test_grain_after_glow_and_exact_bypass(tmp_path, monkeypatch):
    graphs = []

    def capture(cmd, cwd, **kwargs):
        graphs.append(cmd[cmd.index("-vf") + 1])
        (cwd / "preview.mp4").touch()

    monkeypatch.setattr("clipflow.rendering.grade.subprocess.run", capture)
    for i, texture in enumerate((None, FilmGrain(intensity=0), FilmGrain())):
        render_grade_preview(tmp_path / "in.mp4", tmp_path / f"{i}.mp4", stream_index=0,
                             color_range="tv", start=0, end=1, gradient=None, mix=0,
                             glow=Glow(hue=0), grain=texture)
    assert graphs[0] == graphs[1]
    assert "noise=" not in graphs[0]
    assert graphs[2].index("glow.cube") < graphs[2].index("format=yuv420p") < graphs[2].index("noise=")


@pytest.mark.parametrize("bad", [
    {"intensity": 1.1}, {"size": 0}, {"size": 4}, {"seed": -1}, {"seed": 2147483648},
    {"seed": 0.5}, {"shadows": -0.1}, {"highlights": float("nan")}, {"typo": 1},
])
def test_invalid_grain(bad):
    with pytest.raises(ValueError):
        FilmGrain.model_validate(bad)
