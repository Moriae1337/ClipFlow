"""Estimate local motion from the previous input on a CPU."""

import cv2
import numpy as np


def pixel_motion_blur(current, previous, shutter: float, limit: float, cut_threshold: float, samples: int):
    """Integrate the current premultiplied layer along backward optical flow.

    :param shutter: Exposure in fractions of one output frame.
    :param limit: Maximum displacement as a fraction of the shorter canvas side.
    :param cut_threshold: Bypass at this mean absolute normalized luma change.
    """
    h, w = current.shape[:2]
    if not shutter or not limit or min(h, w) < 8:
        return current

    def luma(image):
        values = image[..., :3] @ np.float32([0.2126, 0.7152, 0.0722])
        return np.rint(values.clip(0, 1) * 255).astype(np.uint8)

    a, b = luma(current), luma(previous)
    change = cv2.absdiff(a, b)
    if not change.any() or change.mean() >= 255 * cut_threshold:
        return current
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 17, 4, 5, 1.1, 0)
    speed = cv2.magnitude(flow[..., 0], flow[..., 1])
    # Suppress numerical drift where the local neighborhood is unchanged.
    active = (speed > 0.25) & (cv2.dilate(change, np.ones((5, 5), np.uint8)) > 1)
    if not active.any():
        return current
    weight = np.minimum(1, limit * min(h, w) / np.maximum(speed, 1e-6))
    flow *= np.where(active, weight, 0)[..., None]
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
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
