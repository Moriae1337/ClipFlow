"""Check the highlight pass and FFmpeg bloom composition."""
import numpy as np
import pytest

from clipflow.rendering.bloom import Bloom
from clipflow.rendering.grade import _bloom_filter, render_grade_preview, validate_grade


def test_soft_highlights_tint_and_white_endpoint():
    gray = np.array([0.25, 0.5, 0.75, 1.0])[:, None] * np.ones(3)
    bloom = Bloom(threshold=0.25, softness=0.5, tint="#FF8000")
    result = bloom.highlights(gray)
    np.testing.assert_allclose(result[:, 0], [0, 0.25, 0.75, 1], atol=1e-12)
    np.testing.assert_allclose(result[:, 1], result[:, 0] * 128 / 255)
    np.testing.assert_array_equal(result[:, 2], np.zeros(4))
    np.testing.assert_allclose(Bloom(threshold=0.95).highlights(gray)[-1], [1, 1, 1])


@pytest.mark.parametrize("mode,ffmpeg", [("add", "addition"), ("screen", "screen")])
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

    monkeypatch.setattr("clipflow.rendering.grade.subprocess.run", capture)
    for i, effect in enumerate((None, Bloom(intensity=0), Bloom())):
        render_grade_preview(tmp_path / "in.mp4", tmp_path / f"{i}.mp4", stream_index=0,
                             color_range="tv", start=0, end=1, gradient=None, mix=0,
                             curves={"master": [[0, 0], [1, 1]]}, bloom=effect)
    assert graphs[0] == graphs[1]
    assert "bloom.cube" not in graphs[1]
    assert graphs[2].index("grade.cube") < graphs[2].index("bloom.cube") < graphs[2].index("blend=")


@pytest.mark.parametrize("bad", [
    {"threshold": 1}, {"softness": 0}, {"intensity": 1.1}, {"radius": 0}, {"radius": float("nan")},
    {"blend_mode": "unknown"}, {"tint": "#xyz"}, {"typo": 1},
])
def test_invalid_bloom(bad):
    with pytest.raises(ValueError):
        Bloom.model_validate(bad)
