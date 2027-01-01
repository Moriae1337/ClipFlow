import cv2
import numpy as np
import pytest

from clipflow import fx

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


def test_neutral_settings_keep_the_picture(picture):
    for result in (fx.transform(picture), fx.blur(picture, 0), fx.motion_blur(picture, 0), fx.radial_blur(picture, 0),
                   fx.grade(picture), fx.rgb_split(picture, 0), fx.glow(picture, 0), fx.displace(picture, 1, 0)):
        assert np.array_equal(result, picture)


@pytest.mark.parametrize("angle", [0, 25, -40, 70, 90, 160])
def test_motion_blur_averages_the_whole_line(angle, picture):
    reach = 0.2 * 181
    dx, dy = reach * np.cos(np.radians(angle)), reach * np.sin(np.radians(angle))
    poses = [cv2.warpAffine(picture, np.array([[1, 0, dx * p], [0, 1, dy * p]]), (321, 181),
                            borderMode=cv2.BORDER_REFLECT_101).astype(float) for p in np.linspace(-0.5, 0.5, 65)]
    assert np.abs(fx.motion_blur(picture, 0.2, angle) - np.mean(poses, axis=0)).mean() < 1.5


def test_blend_follows_the_mask(picture):
    mask = np.zeros(picture.shape[:2], np.uint8)
    mask[:, 160:] = 255
    changed = fx.grade(picture, -2)
    result = fx.blend(picture, changed, mask)
    assert np.array_equal(result[:, :160], picture[:, :160]) and np.array_equal(result[:, 160:], changed[:, 160:])
    assert np.array_equal(fx.blend(picture, changed, 0), picture)
