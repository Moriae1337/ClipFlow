"""Check hue emission and the ordering of spatial filters."""
import numpy as np
import pytest

from clipflow.rendering.bloom import Bloom
from clipflow.rendering.glow import Glow
from clipflow.rendering.grade import _halo_filter, render_grade_preview, validate_grade


def test_emission_wraps_red_and_ignores_gray():
    source = np.array([[1, 0, 0.01], [1, 0.01, 0], [0.5, 0.5, 0.5], [0, 1, 0], [0.2, 0.1, 0.1]])
    effect = Glow(hue=0, tint="#FF1530")
    expected = np.zeros_like(source)
    expected[:2] = [1, 21 / 255, 48 / 255]
    np.testing.assert_allclose(effect.emission(source), expected)


def test_radius_is_spatial_and_independent_of_hue_width(tmp_path):
    source = np.array([[1.0, 0.5, 0.0]])
    effect = Glow(hue=0, radius=44, hue_radius=10, blend_mode="add")
    validate_grade(None, 0.65, glow=effect)
    np.testing.assert_array_equal(effect.emission(source), [[0, 0, 0]])
    graph = _halo_filter(tmp_path, effect)
    assert "gblur=sigma=44" in graph and "blend=all_mode=addition" in graph
    assert "grade.cube" not in graph


def test_source_split_precedes_grade_and_bloom(tmp_path, monkeypatch):
    graphs = []

    def capture(cmd, cwd, **kwargs):
        graphs.append(cmd[cmd.index("-vf") + 1])
        (cwd / "preview.mp4").touch()

    monkeypatch.setattr("clipflow.rendering.grade.subprocess.run", capture)
    for i, effect in enumerate((None, Glow(hue=0, intensity=0), Glow(hue=0))):
        render_grade_preview(tmp_path / "in.mp4", tmp_path / f"{i}.mp4", stream_index=0,
                             color_range="tv", start=0, end=1, gradient=["#000000", "#0000FF"],
                             mix=1, bloom=Bloom(), glow=effect)
    assert graphs[0] == graphs[1]
    graph = graphs[2]
    assert graph.index("split=2[glow_input]") < graph.index("grade.cube") < graph.index("bloom.cube")
    assert "[glow_light]lut3d=glow.cube" in graph
    assert graph.index("[bloom_halo]blend=") < graph.index("[glow_halo]blend=")


@pytest.mark.parametrize("bad", [
    {"hue": 360}, {"hue_radius": -1}, {"radius": 0}, {"intensity": 1.1}, {"tint": "red"},
    {"blend_mode": "oops"}, {"min_chroma": 1}, {"feather": float("nan")}, {"typo": 1},
])
def test_invalid_glow(bad):
    with pytest.raises(ValueError):
        Glow.model_validate({"hue": 0, **bad})
