"""Check each color grading control on small arrays."""

import numpy as np
import pytest

from clipflow.picture.rendering.grade import (
    ColorMask,
    LumaMask,
    PrimaryGrade,
    SelectiveColor,
    _cube,
    apply_selective,
    validate_grade,
)


def test_exposure_doubles_linear_light():
    linear = np.array([[0.005, 0.1, 0.5]])
    rgb = np.where(linear < 0.018, linear * 4.5, 1.099 * linear ** 0.45 - 0.099)
    expected = np.array([[0.045, 1.099 * 0.2 ** 0.45 - 0.099, 1.0]])
    np.testing.assert_allclose(PrimaryGrade(exposure=1).apply(rgb), expected)


def test_saturation_zero_and_gradient_order():
    primary = PrimaryGrade(saturation=0)
    validate_grade(None, 0.65, primary=primary)
    np.testing.assert_allclose(primary.apply(np.array([[1., 0., 0.]])), [[0.2126] * 3])
    cube = _cube(["#0000FF", "#FF0000"], 1, primary=primary)
    np.testing.assert_allclose(cube[0], [0, 0, 1])
    np.testing.assert_allclose(cube[-1], [1, 0, 0])


def test_curve_order_and_standalone_mode():
    curves = {"master": [[0, 0], [0.5, 0.75], [1, 1]], "blue": [[0, 0], [1, 0.5]]}
    validate_grade(None, 0.65, curves)
    rgb = _cube(None, 0.65, curves)
    np.testing.assert_allclose(rgb[len(rgb) // 2], [0.75, 0.75, 0.375])
    np.testing.assert_allclose(rgb, _cube(["#112233", "#FFFFFF"], 0, curves))


def test_gate_uses_original_rgb_after_all_adjustments():
    original = _cube(None, 0)
    args = (["#030510", "#d3ebf2"], 0.78, {"red": [[0, 1], [1, 0]]},
            PrimaryGrade(exposure=1), [SelectiveColor(hue=0, restore=1, hue_shift=120)])
    global_grade = _cube(*args)
    mask = LumaMask(low=0, high=0.24, feather=0.32)
    result = _cube(*args, luma_mask=mask)
    np.testing.assert_allclose(result, original + mask.weights(original) * (global_grade - original))
    np.testing.assert_allclose(result[32], [0, 1, 0], atol=1e-5)
    np.testing.assert_array_equal(result[-1], original[-1])
    curves = {"red": [[0, 0], [1, 0]]}
    np.testing.assert_array_equal(_cube(None, 0, curves, luma_mask=mask)[-1], original[-1])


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


def test_color_mask_complements_full_restore():
    key = dict(hue=28, radius=13, feather=12, min_chroma=0.06)
    args = (["#030510", "#d3ebf2"], 0.78)
    restored = _cube(*args, selective=[SelectiveColor(**key, restore=1)])
    inside = _cube(*args, color_mask=ColorMask(**key))
    np.testing.assert_allclose(inside + restored, _cube(None, 0) + _cube(*args), atol=1e-7)
