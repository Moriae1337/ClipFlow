"""Verify direct temporal effects on chronological frame history."""

import numpy as np
import pytest

from clipflow.sdk import echo, pixel_motion_blur, trails


def test_echo_uses_only_available_delayed_frames():
    frames = np.zeros((7, 1, 3, 4), np.float32)
    frames[..., :3] = np.arange(7)[:, None, None, None] / 8
    frames[..., 3] = 1
    frames.flags.writeable = False
    result = echo(frames[6], frames[:6], delay=2, copies=2, decay=0.5)
    np.testing.assert_allclose(result[..., 0] * 8, (6 + 4 * 0.5 + 2 * 0.25) / 1.75)
    np.testing.assert_array_equal(result[..., 3], 1)
    np.testing.assert_array_equal(echo(frames[1], frames[:1]), frames[1])


def test_trails_keep_channel_peaks_without_mutating_source():
    frames = np.array([[[[1, 0, 0]]], [[[0, 1, 0]]], [[[0, 0, 1]]]], np.float32)
    frames.flags.writeable = False
    result = trails(frames[2], frames[:2], decay=0.5)
    np.testing.assert_allclose(result, [[[0.25, 0.5, 1]]])
    np.testing.assert_array_equal(trails(frames[2], []), frames[2])


def test_pixel_motion_blur_detects_motion_and_bypasses_cuts():
    current = np.zeros((64, 64, 3), np.float32)
    current[20:44, 20:44] = 1
    current.flags.writeable = False
    previous = np.roll(current, 4, axis=1)
    result = pixel_motion_blur(current, previous)
    assert np.any((result > 0) & (result < 1))
    np.testing.assert_array_equal(pixel_motion_blur(current, 1 - current), current)
    np.testing.assert_array_equal(pixel_motion_blur(current, current), current)


def test_invalid_temporal_parameters():
    frame = np.zeros((8, 8, 3), np.float32)
    raw = frame.astype(np.uint8)
    with pytest.raises(ValueError, match="normalized float"):
        pixel_motion_blur(raw, raw)
    with pytest.raises(ValueError, match="delay"):
        echo(frame, [], delay=0)
    with pytest.raises(ValueError, match="decay"):
        trails(frame, [], decay=1.2)
    with pytest.raises(ValueError, match="samples"):
        pixel_motion_blur(frame, frame, samples=0)
