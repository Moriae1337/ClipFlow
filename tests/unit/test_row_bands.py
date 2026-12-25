import numpy as np
import pytest

from clipflow.picture.rendering.raster import rows
from clipflow.picture.rendering.raster.blend import _encode_rows, _rgb_rows, encode_rgb, straight_rgb


@pytest.fixture
def layer():
    rng = np.random.default_rng(3)
    image = rng.uniform(16, 235, (101, 64, 4)).astype(np.float32)
    image[..., 3] = rng.choice([0, 0.5, 1], (101, 64))
    image[40:, :, 3] = 1
    image[..., :3] *= image[..., 3:]
    return image


def test_bands_cover_every_row_once_even_when_nested():
    seen = np.zeros(101, int)

    def outer(band):
        def inner(part):
            seen[band][part] += 1

        rows.by_rows(inner, len(seen[band]), 5)  # Runs in place instead of waiting for the busy pool.

    rows.by_rows(outer, 101, 7)
    assert (seen == 1).all()


def test_a_failure_in_one_band_reaches_the_caller():
    def fail(band):
        if band.start == 48:
            raise ValueError("bad band")

    with pytest.raises(ValueError, match="bad band"):
        rows.by_rows(fail, 101)


def test_banded_color_conversion_matches_the_whole_picture(layer):
    rgb = straight_rgb(layer, "bt709")
    np.testing.assert_array_equal(rgb, _rgb_rows(layer, "bt709"))
    np.testing.assert_array_equal(encode_rgb(rgb, "bt709"), _encode_rows(rgb, "bt709"))
