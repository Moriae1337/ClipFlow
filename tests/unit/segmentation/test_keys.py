"""Verify key coverage and input conventions without inference packages."""

import numpy as np
import pytest

from clipflow.segmentation.keys import key_mask


def test_ramps_inversion_and_straight_alpha():
    frame = np.array([[[0, 0, 0, 255], [128, 128, 128, 51], [255, 255, 255, 0]]], np.uint8)
    original = frame.copy()
    np.testing.assert_array_equal(key_mask(frame, kind="alpha"), [[255, 51, 0]])
    np.testing.assert_array_equal(key_mask(frame, kind="alpha", invert=True), [[0, 204, 255]])
    for kind, expected in [("luma", [0, 128, 255]), ("color", [255, 127, 0])]:
        settings = dict(kind=kind, color=(0, 0, 0), low=0, high=1)
        np.testing.assert_array_equal(key_mask(frame, **settings), [expected])
        np.testing.assert_array_equal(key_mask(frame, invert=True, **settings), 255 - np.array([expected]))
    np.testing.assert_array_equal(frame, original)


def test_chroma_ignores_neutral_offset_and_color_selects_near_pixels():
    rgb = np.array([[[0, 160, 0], [80, 240, 80], [255, 0, 0]]], np.uint8)
    settings = dict(color=(0, 160, 0), low=0.05, high=0.2)
    np.testing.assert_array_equal(key_mask(rgb, kind="chroma", **settings), [[0, 0, 255]])
    np.testing.assert_array_equal(key_mask(rgb, kind="color", **settings), [[255, 0, 0]])
    np.testing.assert_array_equal(key_mask(rgb, kind="chroma", invert=True, **settings), [[255, 255, 0]])


def test_reject_undefined_key_settings():
    rgb = np.zeros((1, 2, 3), np.uint8)
    for kwargs in [
        dict(kind="alpha"),
        dict(kind="luma", low=0.3, high=0.3),
        dict(kind="chroma", color=(0, -1, 0)),
        dict(kind="other"),
    ]:
        with pytest.raises(ValueError):
            key_mask(rgb, **kwargs)
    with pytest.raises(ValueError):
        key_mask(rgb.astype(float), kind="luma")
