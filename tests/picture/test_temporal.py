import numpy as np

from clipflow import echo, pixel_motion_blur


def test_echo_uses_only_available_delayed_frames():
    frames = np.zeros((7, 1, 3, 4), np.float32)
    frames[..., :3] = np.arange(7)[:, None, None, None] / 8
    frames[..., 3] = 1
    frames.flags.writeable = False
    result = echo(frames[6], frames[:6], delay=2, copies=2, decay=0.5)
    np.testing.assert_allclose(result[..., 0] * 8, (6 + 4 * 0.5 + 2 * 0.25) / 1.75)
    np.testing.assert_array_equal(result[..., 3], 1)
    np.testing.assert_array_equal(echo(frames[1], frames[:1]), frames[1])


def test_pixel_motion_blur_detects_motion_and_bypasses_cuts():
    current = np.zeros((64, 64, 3), np.float32)
    current[20:44, 20:44] = 1
    current.flags.writeable = False
    previous = np.roll(current, 4, axis=1)
    result = pixel_motion_blur(current, previous)
    assert np.any((result > 0) & (result < 1))
    np.testing.assert_array_equal(pixel_motion_blur(current, 1 - current), current)
    np.testing.assert_array_equal(pixel_motion_blur(current, current), current)
