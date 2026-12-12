import numpy as np
import pytest

from clipflow.scenes.refinement.frame_similarity import (
    measure_frame_similarity,
)


def test_identical_frames():
    frame = np.zeros((90, 160, 3), dtype=np.uint8)

    result = measure_frame_similarity(frame, frame)

    assert result.mean_difference == 0.0
    assert result.changed_ratio == 0.0


def test_completely_different_frames():
    first = np.zeros((90, 160, 3), dtype=np.uint8)
    second = np.full_like(first, 255)

    result = measure_frame_similarity(first, second)

    assert result.mean_difference == 255.0
    assert result.changed_ratio == 1.0


def test_small_uniform_noise():
    first = np.full((90, 160, 3), 100, dtype=np.uint8)
    second = np.full_like(first, 101)

    result = measure_frame_similarity(first, second)

    assert result.mean_difference == 1.0
    assert result.changed_ratio == 0.0


def test_local_motion_is_measured():
    first = np.zeros((100, 100, 3), dtype=np.uint8)
    second = first.copy()
    second[:10, :10] = 255

    result = measure_frame_similarity(first, second)

    assert result.mean_difference == pytest.approx(2.55)
    assert result.changed_ratio == pytest.approx(0.01)


def test_single_channel_change_counts_as_one_pixel():
    first = np.zeros((10, 10, 3), dtype=np.uint8)
    second = first.copy()
    second[0, 0, 2] = 255

    result = measure_frame_similarity(first, second)

    assert result.changed_ratio == pytest.approx(0.01)


@pytest.mark.parametrize("threshold", [-1, 256, True, 1.5])
def test_invalid_pixel_threshold(threshold):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        measure_frame_similarity(
            frame, frame, pixel_threshold=threshold
        )


@pytest.mark.parametrize(
    "invalid",
    [
        np.zeros((10, 20, 3), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
        np.zeros((0, 0, 3), dtype=np.uint8),
    ],
)
def test_invalid_frames(invalid):
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        measure_frame_similarity(frame, invalid)
