"""Check each color grading control on small arrays."""

import numpy as np
import pytest

from clipflow.picture.rendering.grade import (
    PrimaryGrade,
    SelectiveColor,
    apply_selective,
    map_rgb,
    validate_grade,
)


def rgb_grid():
    return np.array([[0., 0., 0.], [0.5, 0.5, 0.5], [1., 1., 1.]])


def test_exposure_doubles_linear_light():
    linear = np.array([[0.005, 0.1, 0.5]])
    rgb = np.where(linear < 0.018, linear * 4.5, 1.099 * linear ** 0.45 - 0.099)
    expected = np.array([[0.045, 1.099 * 0.2 ** 0.45 - 0.099, 1.0]])
    np.testing.assert_allclose(PrimaryGrade(exposure=1).apply(rgb), expected)


def test_saturation_zero_and_gradient_order():
    primary = PrimaryGrade(saturation=0)
    validate_grade(None, 0.65, primary=primary)
    np.testing.assert_allclose(primary.apply(np.array([[1., 0., 0.]])), [[0.2126] * 3])
    cube = map_rgb(primary.apply(rgb_grid()), ["#0000FF", "#FF0000"], 1)
    np.testing.assert_allclose(cube[0], [0, 0, 1])
    np.testing.assert_allclose(cube[-1], [1, 0, 0])


def test_curve_order_and_standalone_mode():
    curves = {"master": [[0, 0], [0.5, 0.75], [1, 1]], "blue": [[0, 0], [1, 0.5]]}
    validate_grade(None, 0.65, curves)
    rgb = map_rgb(rgb_grid(), None, 0.65, curves)
    np.testing.assert_allclose(rgb[len(rgb) // 2], [0.75, 0.75, 0.375])
    np.testing.assert_allclose(rgb, map_rgb(rgb_grid(), ["#112233", "#FFFFFF"], 0, curves))


def test_ordered_hsl_uses_original_key():
    source = np.array([[1., 0., 0.]])
    shift = SelectiveColor(hue=0, hue_shift=120)
    adjust = SelectiveColor(hue=0, saturation=0.5, lightness=0.1)
    result = apply_selective(source, source, [shift, adjust])
    np.testing.assert_allclose(result, [[0.4, 0.8, 0.4]], atol=1e-5)


def test_selective_rule_limit():
    rules = [SelectiveColor(hue=0, restore=1)]
    validate_grade(None, 0, selective=rules)
    with pytest.raises(ValueError, match="8 selective"):
        validate_grade(None, 0, selective=rules * 9)


@pytest.mark.parametrize("master", [False, True])
def test_per_channel_curves_preserve_the_shared_grid(master):
    grid = rgb_grid()
    grid.flags.writeable = False
    curves = {"red": [[0, 1], [1, 0]]}
    if master:
        curves["master"] = [[0, 0], [1, 1]]
    result = map_rgb(grid, None, 0, curves)
    np.testing.assert_array_equal(result[:, 0], 1 - grid[:, 0])
    np.testing.assert_array_equal(result[:, 1:], grid[:, 1:])
