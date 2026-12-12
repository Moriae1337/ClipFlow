"""Verify selective HSL behavior on source and graded RGB samples."""
import colorsys

import numpy as np
import pytest

from clipflow.rendering.grade import _cube, validate_grade
from clipflow.rendering.selective import SelectiveColor, apply_selective


def test_hue_wrap_and_soft_falloff():
    source = np.array([colorsys.hls_to_rgb(h / 360, 0.5, 1) for h in (359, 1, 12, 24, 150)])
    rule = SelectiveColor(hue=0, radius=8, feather=8, restore=1)
    result = apply_selective(source, np.zeros_like(source), [rule])
    np.testing.assert_allclose(result, source * np.array([1, 1, 0.5, 0, 0])[:, None], atol=1e-5)


def test_gray_and_low_chroma_are_excluded():
    source = np.array([[0.5, 0.5, 0.5], [0.55, 0.5, 0.5]])
    grade = np.zeros_like(source)
    np.testing.assert_array_equal(apply_selective(source, grade, [SelectiveColor(hue=0, restore=1)]), grade)


def test_ordered_hsl_uses_original_key():
    source = np.array([[1., 0., 0.]])
    shift = SelectiveColor(hue=0, hue_shift=120)
    adjust = SelectiveColor(hue=0, saturation=0.5, lightness=0.1)
    result = apply_selective(source, source, [shift, adjust])
    np.testing.assert_allclose(result, [[0.4, 0.8, 0.4]], atol=1e-5)


def test_source_survives_in_place_curve():
    curves = {"red": [[0, 0], [1, 0]]}
    rules = [SelectiveColor(hue=0, restore=1)]
    np.testing.assert_allclose(_cube(None, 0, curves, selective=rules)[32], [1, 0, 0])
    np.testing.assert_array_equal(_cube(None, 0, curves), _cube(None, 0, curves, selective=[]))
    validate_grade(None, 0, selective=rules)
    with pytest.raises(ValueError, match="8 selective"):
        validate_grade(None, 0, selective=rules * 9)


@pytest.mark.parametrize("options", [
    {"hue": 360}, {"hue": -1}, {"feather": 0}, {"saturation": 3}, {"restore": -1},
    {"min_chroma": 1}, {"lightness": float("nan")}, {"hue_shift": 181}, {"typo": 0},
])
def test_invalid_rule(options):
    with pytest.raises(ValueError):
        SelectiveColor.model_validate({"hue": 0, **options})
