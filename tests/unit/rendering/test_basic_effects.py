"""Check the shared form and the visible result of the ten basic effects."""

import cv2
import numpy as np
import pytest

from clipflow.sdk import fx

CALLS = {
    "transform": lambda image, frame: fx.transform(image, 1.2, 5),
    "shake": lambda image, frame: fx.shake(image, frame),
    "blur": lambda image, frame: fx.blur(image, 0.03),
    "motion_blur": lambda image, frame: fx.motion_blur(image, 0.1, 30),
    "radial_blur": lambda image, frame: fx.radial_blur(image, 0.2, 5),
    "glow": lambda image, frame: fx.glow(image, threshold=0.3),
    "rgb_split": lambda image, frame: fx.rgb_split(image, 0.02),
    "grade": lambda image, frame: fx.grade(image, 0.3, 1.2, 1.3, 0.2, 0.05),
    "grain": lambda image, frame: fx.grain(image, frame),
    "displace": lambda image, frame: fx.displace(image, frame),
}


@pytest.fixture
def picture():
    small = np.random.default_rng(3).integers(0, 256, (9, 13, 3), np.uint8)
    return cv2.resize(small, (321, 181), interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize("name", CALLS)
def test_effect_returns_a_new_repeatable_picture(name, picture):
    before = picture.copy()
    result = CALLS[name](picture, 5)
    assert result.shape == picture.shape and result.dtype == np.uint8
    assert np.array_equal(picture, before) and not np.array_equal(result, before)
    assert np.array_equal(result, CALLS[name](picture, 5))


@pytest.mark.parametrize("name", ["shake", "grain", "displace"])
def test_moving_effects_change_between_frames(name, picture):
    assert not np.array_equal(CALLS[name](picture, 5), CALLS[name](picture, 6))


def test_neutral_settings_keep_the_picture(picture):
    for result in (fx.transform(picture), fx.blur(picture, 0), fx.motion_blur(picture, 0), fx.radial_blur(picture, 0),
                   fx.grade(picture), fx.rgb_split(picture, 0), fx.glow(picture, 0), fx.displace(picture, 1, 0)):
        assert np.array_equal(result, picture)


def test_smear_is_even_and_centered():
    dot = np.zeros((401, 401, 3), np.uint8)
    dot[199:202, 199:202] = 255
    row = fx.motion_blur(dot, 0.2)[200, :, 0].astype(float)
    seen = np.flatnonzero(row)
    assert abs((row * np.arange(401)).sum() / row.sum() - 200) < 1
    assert 76 <= np.ptp(seen) <= 88
    assert row[seen[4:-4]].min() > 0.6 * row.max()


def test_impact_shake_dies_out(picture):
    late = fx.shake(picture, 200, decay=0.2)
    assert np.abs(late.astype(int) - picture).max() <= 1


def test_blend_follows_the_mask(picture):
    mask = np.zeros(picture.shape[:2], np.uint8)
    mask[:, 160:] = 255
    changed = fx.grade(picture, -2)
    result = fx.blend(picture, changed, mask)
    assert np.array_equal(result[:, :160], picture[:, :160]) and np.array_equal(result[:, 160:], changed[:, 160:])
    assert np.array_equal(fx.blend(picture, changed, 0), picture)
