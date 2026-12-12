"""Check color masks against existing source-keyed controls."""
import numpy as np
import pytest

from clipflow.rendering.grade import PrimaryGrade, _cube
from clipflow.rendering.luma import LumaMask
from clipflow.rendering.selective import ColorMask, SelectiveColor


def test_red_mask_wrap_and_gray():
    rgb = np.array([[1., 0., 0.01], [1., 0.01, 0.], [0., 1., 0.], [0.5, 0.5, 0.5]])
    np.testing.assert_allclose(ColorMask(hue=0).weights(rgb).ravel(), [1, 1, 0, 0])


def test_color_mask_uses_original_and_intersects_luma():
    source = _cube(None, 0)
    mask = ColorMask(hue=28, radius=13, feather=12, min_chroma=0.06)
    luma = LumaMask(low=0, high=0.4, feather=0.3)
    curves = {"red": [[0, 1], [1, 0]]}
    rules = [SelectiveColor(hue=28, hue_shift=120)]
    for primary in (PrimaryGrade(), PrimaryGrade(exposure=1)):
        args = (["#030510", "#d3ebf2"], 0.78, curves, primary, rules)
        delta = _cube(*args) - source
        actual = _cube(*args, luma_mask=luma, color_mask=mask)
        expected = source + mask.weights(source) * luma.weights(source) * delta
        np.testing.assert_allclose(actual, expected, atol=1e-7)
    np.testing.assert_array_equal(_cube(None, 0, curves, color_mask=mask)[-1], source[-1])


def test_color_mask_complements_full_restore():
    key = dict(hue=28, radius=13, feather=12, min_chroma=0.06)
    args = (["#030510", "#d3ebf2"], 0.78)
    restored = _cube(*args, selective=[SelectiveColor(**key, restore=1)])
    inside = _cube(*args, color_mask=ColorMask(**key))
    np.testing.assert_allclose(inside + restored, _cube(None, 0) + _cube(*args), atol=1e-7)


@pytest.mark.parametrize("bad", [{"hue": 360}, {"radius": -1}, {"feather": 0}, {"restore": 1}, {"invert": True}])
def test_invalid_color_mask(bad):
    with pytest.raises(ValueError):
        ColorMask.model_validate({"hue": 0, **bad})
