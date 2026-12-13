"""Render the portable composition effect stack on premultiplied pixels."""

from math import ceil, cos, radians, sin

import cv2
import numpy as np

from clipflow.contracts.effect_stack import EffectStack, MotionTileSample
from clipflow.contracts.blur import BlurSample
from clipflow.contracts.transform import TransformSample
from clipflow.contracts.mask import MaskSample


def mask_coverage(mask: MaskSample, width: int, height: int, *, preview: bool = False) -> np.ndarray:
    """Compute pixel-center coverage using the requested legacy boundary policy."""
    # Hard and subpixel edges are sensitive to rounding at the inclusion boundary.
    dtype = np.float64 if preview or mask.feather_px < 1 else np.float32
    dx = np.arange(width, dtype=dtype) + 0.5 - mask.x_px
    dy = np.arange(height, dtype=dtype)[:, None] + 0.5 - mask.y_px
    angle = mask.angle_deg % 360
    if preview:
        # Preserve Animation's rounding at hard diagonal boundaries.
        rad = np.deg2rad(angle)
        c, s = np.round([np.cos(rad), np.sin(rad)], 15)
    elif angle % 90 == 0:
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(angle // 90)]
    else:
        c, s = cos(radians(angle)), sin(radians(angle))
    x = c * dx + s * dy
    a, b = mask.width_px / 2, mask.height_px / 2
    if mask.shape == "linear":
        distance = -x
    elif not a or not b:
        return np.full((height, width), float(mask.invert), dtype=np.float32)
    else:
        y = -s * dx + c * dy
        if mask.shape == "ellipse":
            distance = (1 - np.hypot(x / a, y / b)) * min(a, b)
        else:
            distance = np.minimum(a - np.abs(x), b - np.abs(y))
    if mask.feather_px:
        t = np.clip(0.5 + distance / mask.feather_px, 0, 1)
        alpha = t * t * (3 - 2 * t)
    else:
        alpha = distance >= 0
    return (1 - alpha if mask.invert else alpha).astype(np.float32)


def _blur(layer: np.ndarray, blur: BlurSample) -> np.ndarray:
    """Use a three-sigma kernel and refuse unsupported oblique anisotropy."""
    a, b = blur.sigma_px, blur.perpendicular_px
    if not a:
        return layer
    if a > max(layer.shape[:2]):
        raise ValueError("CPU blur sigma exceeds the longer canvas side.")
    if a != b:
        angle = blur.angle_deg % 180
        if angle == 90:
            a, b = b, a
        elif angle != 0:
            raise ValueError("Directional CPU blur requires a horizontal or vertical axis.")
    size = (2 * ceil(3 * a) + 1, 2 * ceil(3 * b) + 1)
    return cv2.GaussianBlur(layer, size, sigmaX=a, sigmaY=b)


def _warp(layer: np.ndarray, op: TransformSample, border: int = cv2.BORDER_REFLECT_101) -> np.ndarray:
    """Map pixel centers with bilinear interpolation and the selected edge policy."""
    if layer.shape[2] == 3:
        # Legacy Animation passes a single-precision pivot through OpenCV.
        pivot = (op.anchor_x_px - 0.5, op.anchor_y_px - 0.5)
        matrix = cv2.getRotationMatrix2D(pivot, -op.rotation_deg, op.scale)
        matrix[:, 2] += (op.offset_x_px, op.offset_y_px)
    else:
        angle = radians(op.rotation_deg)
        c, s = op.scale * cos(angle), op.scale * sin(angle)
        x, y = op.map_point(0.5, 0.5)
        matrix = np.array([[c, -s, x - 0.5], [s, c, y - 0.5]])
    height, width = layer.shape[:2]
    return cv2.warpAffine(layer, matrix, (width, height), borderMode=border)


def apply_sample(image, op):
    """Apply a single sampled layer operation."""
    height, width = image.shape[:2]
    if isinstance(op, TransformSample):
        return _warp(image, op)
    elif isinstance(op, MotionTileSample):
        border = {
            "mirror": cv2.BORDER_REFLECT,
            "repeat": cv2.BORDER_WRAP,
            "transparent": cv2.BORDER_CONSTANT,
        }[op.mode]
        return _warp(image, op.transform, border)
    elif isinstance(op, MaskSample):
        return image * mask_coverage(op, width, height)[:, :, None]
    elif isinstance(op, BlurSample):
        return _blur(image, op)
    elif isinstance(op, float):
        return image * op
    else:
        raise TypeError("Unsupported effect sample.")


def render_stack(layer: np.ndarray, stack: EffectStack, frame: int, *, frame_count: int) -> np.ndarray:
    """Evaluate each shutter sample on the original layer."""
    height, width = layer.shape[:2]
    poses = stack.motion_blur.sample_frames(frame, frame_count=frame_count)
    total = None
    for pose in poses:
        image = layer
        for op in stack.sample(
            frame / frame_count, width=width, height=height, transform_progress=pose / frame_count
        ):
            image = apply_sample(image, op)
        if len(poses) == 1:
            return image
        total = image if total is None else total + image
    return total / len(poses)
