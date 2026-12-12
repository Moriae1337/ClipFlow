"""Choose an output frame strategy from prepared source evidence."""

from dataclasses import dataclass
from typing import Literal, Optional

from clipflow.contracts.time_map import FrameSelection


@dataclass(frozen=True)
class InterpolationDecision:
    """Keep the selected source frames alongside the requested action."""

    action: Literal["original", "interpolate", "repeat", "cut", "native"]
    frame: FrameSelection


def decide_interpolation(
    frame: FrameSelection,
    *,
    enabled: bool,
    scene_cut: bool = False,
    repeated: bool = False,
) -> InterpolationDecision:
    """Choose how to produce a requested output frame.

    :param scene_cut: A cut separates the two selected source frames.
    :param repeated: The pair is a confirmed repeat, excluding review candidates.
    """
    if frame.left == frame.right:
        action = "original"
    elif scene_cut:
        action = "cut"
    elif not enabled:
        action = "native"
    elif repeated:
        action = "repeat"
    else:
        action = "interpolate"

    return InterpolationDecision(action, frame)


def choose_backend(mode: str, alpha: float, *, rife_available: bool = True) -> str:
    """Choose an eligible model after cut and repeat checks."""
    if mode == "auto":
        if alpha < 0.125:
            return "native"
        return "rife" if rife_available else "film"
    return mode


def candidate_issue(left, right, image, alpha: float) -> Optional[str]:
    """Flag gross unsupported edges or a near-exact double exposure on BGR thumbnails."""
    import cv2
    import numpy as np

    a, b, c = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (left, right, image))
    low, high = cv2.min(a, b), cv2.max(a, b)
    # Allow small displacements and subpixel filtering around existing contours.
    kernel = np.ones((5, 5), np.uint8)
    outside = cv2.max(cv2.subtract(cv2.erode(low, kernel), c),
                      cv2.subtract(c, cv2.dilate(high, kernel)))
    unsupported = outside > 48
    share = unsupported.mean()
    if share > 0.05:
        return "warp"

    moving = cv2.absdiff(a, b) > 48
    if 0.2 <= alpha <= 0.8 and moving.sum() >= 128:
        blend = cv2.addWeighted(a, 1 - alpha, b, alpha, 0)
        matched = moving & (cv2.absdiff(c, blend) < 4)
        if matched.sum() > 0.9 * moving.sum():
            return "ghost"
        if matched.sum() >= 128:
            def count(mask):
                return cv2.boxFilter(mask.astype(np.uint8), cv2.CV_32S, (32, 32),
                                     normalize=False, borderType=cv2.BORDER_CONSTANT)

            hits = count(matched)
            if np.any((hits >= 128) & (hits > 0.95 * count(moving))):
                return "ghost"

    # A local anomaly does not justify replacing the entire frame.
    if share > 0.002:
        excess = unsupported.astype(np.float32) - moving.astype(np.float32) * 0.5
        if cv2.blur(excess, (32, 32), borderType=cv2.BORDER_CONSTANT).max() > 0.5:
            return "local_warp"
    return None
