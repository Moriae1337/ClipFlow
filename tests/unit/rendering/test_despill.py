"""Check channel selection and premultiplied spill suppression."""

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.contracts.despill import Despill
from clipflow.rendering.despill import apply_despill


@pytest.mark.parametrize("target", [1, 2])
def test_global_preserves_alpha_and_scales_protection(target):
    source = np.array([[[0.1, 0.1, 0.1, 0.5]] * 3 + [[0, 0, 0, 0]]], np.float32)
    source[0, :3, target] = 0.4
    source.setflags(write=False)
    config = Despill(screen="green" if target == 1 else "blue", scope="global")
    result = apply_despill(
        source,
        config,
        strength=0.5,
        object_alpha=source[..., 3],
        protection=np.array([[0, 0.5, 1, 0]], np.float32),
    )
    np.testing.assert_allclose(result[0, :, target], [0.25, 0.325, 0.4, 0])
    other = [0, 3 - target, 3]
    np.testing.assert_array_equal(result[..., other], source[..., other])


def test_edge_radius_keeps_opaque_interior_and_neutral_pixels():
    image = np.ones((3, 6, 4), np.float32)
    image[..., :3] = (0.2, 0.8, 0.1)
    image[:, 0] = 0
    image[:, 1] *= 0.5
    image[:, 2, 0] = 0.9
    result = apply_despill(image, Despill(edge_width_px=2), strength=1, object_alpha=image[..., 3])
    np.testing.assert_allclose(result[1, :, 1], [0, 0.1, 0.8, 0.2, 0.8, 0.8])
    np.testing.assert_array_equal(result[..., 3], image[..., 3])


def test_invalid_controls_fail_before_render():
    for fields in ({"edge_width_px": 0}, {"strength": 1.1}, {"screen": "red"}, {"scope": "auto"}):
        with pytest.raises(ValidationError):
            Despill(**fields)
