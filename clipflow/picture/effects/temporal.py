"""Apply temporal effects to normalized float RGB or premultiplied RGBA frames."""

from collections.abc import Iterator, Sequence
from typing import Any

import cv2
import numpy as np

_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)  # BT.709 weights of red, green and blue.


def _check_frames(current: np.ndarray, previous: np.ndarray) -> None:
    if current.shape != previous.shape or current.dtype != previous.dtype:
        raise ValueError("Expected matching frames.")
    if current.ndim != 3 or current.shape[2] not in (3, 4) or current.dtype not in (np.float32, np.float64):
        raise ValueError("Expected normalized float RGB or premultiplied RGBA frames.")


def pixel_motion_blur(
    current: np.ndarray, previous: np.ndarray, shutter: float = 0.5, limit: float = 0.1,
    cut_threshold: float = 0.28, samples: int = 9,
) -> np.ndarray:
    """Integrate the current premultiplied layer along backward optical flow.

    Args:
        shutter: Exposure in fractions of one output frame.
        limit: Maximum displacement as a fraction of the shorter canvas side.
        cut_threshold: Bypass at this mean absolute normalized luma change.
    """
    if not 0 <= shutter <= 2 or not 0 <= limit <= 0.5 or not 0 <= cut_threshold <= 1:
        raise ValueError("Expected shutter in [0, 2], limit in [0, 0.5], and cut_threshold in [0, 1].")
    if not isinstance(samples, int) or not 2 <= samples <= 32:
        raise ValueError("Expected 2 to 32 blur samples.")
    _check_frames(current, previous)
    h, w = current.shape[:2]
    if not shutter or not limit or min(h, w) < 8:
        return current

    def luma(image: np.ndarray) -> np.ndarray:
        values = image[..., :3] @ _LUMA
        return np.rint(values.clip(0, 1) * 255).astype(np.uint8)

    a, b = luma(current), luma(previous)
    change = cv2.absdiff(a, b)
    if not change.any() or change.mean() >= 255 * cut_threshold:
        return current
    blank: Any = None  # OpenCV accepts a missing first guess; its type hints do not.
    flow = cv2.calcOpticalFlowFarneback(a, b, blank, 0.5, 4, 17, 4, 5, 1.1, 0)
    speed = cv2.magnitude(flow[..., 0], flow[..., 1])
    # Suppress numerical drift where the local neighborhood is unchanged.
    active = (speed > 0.25) & (cv2.dilate(change, np.ones((5, 5), np.uint8)) > 1)
    if not active.any():
        return current
    weight = np.minimum(1, limit * min(h, w) / np.maximum(speed, 1e-6))
    flow *= np.where(active, weight, 0)[..., None]
    x, y = np.arange(w, dtype=np.float32)[None, :], np.arange(h, dtype=np.float32)[:, None]
    result = np.zeros_like(current)
    for i in range(samples):
        t = shutter * ((i + 0.5) / samples - 0.5)
        result += cv2.remap(
            current,
            x + t * flow[..., 0],
            y + t * flow[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
    result /= samples
    np.copyto(result, current, where=~active[..., None])
    return result


def _copies(current: np.ndarray, history: Sequence[np.ndarray], delay: int, copies: int,
            decay: float) -> Iterator[tuple[np.ndarray, float]]:
    """Yield earlier frames, newest first, with their fading weights."""
    if not isinstance(delay, int) or not isinstance(copies, int) or min(delay, copies) < 1:
        raise ValueError("Expected positive integer delay and copies.")
    if not 0 <= decay <= 1:
        raise ValueError("Expected decay in [0, 1].")
    for n in range(1, min(copies, len(history) // delay) + 1):
        previous = history[-n * delay]
        _check_frames(current, previous)
        yield previous, decay ** n


def echo(
    current: np.ndarray, history: Sequence[np.ndarray], *, delay: int = 2, copies: int = 3, decay: float = 0.7,
) -> np.ndarray:
    """Average the current frame with fading copies spaced by `delay` frames.

    Pass earlier frames from this shot in chronological order, excluding `current`.
    """
    result = current.copy()
    total = 1.0
    for previous, weight in _copies(current, history, delay, copies, decay):
        result += previous * weight
        total += weight
    result /= total
    return result


def trails(
    current: np.ndarray, history: Sequence[np.ndarray], *, delay: int = 1, copies: int = 6, decay: float = 0.7,
) -> np.ndarray:
    """Keep the brightest channel values across copies spaced by `delay` frames.

    Pass earlier frames from this shot in chronological order, excluding `current`.
    """
    result = current.copy()
    for previous, weight in _copies(current, history, delay, copies, decay):
        np.maximum(result, previous * weight, out=result)
    return result
