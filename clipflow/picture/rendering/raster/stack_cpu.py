"""Evaluate sampled effects on premultiplied float32 layers with OpenCV."""

from math import ceil
from typing import Any, Callable, Literal, Optional

import cv2
import numpy as np

from clipflow.core.contracts.effects.blur import (
    AberrationSample,
    BlurSample,
    DirectionalBlurSample,
    ZoomBlurSample,
)
from clipflow.core.contracts.effects.effect_stack import (
    EffectStack,
    LayerSample,
    PythonSample,
)
from clipflow.core.contracts.effects.lights import LightSample
from clipflow.core.contracts.effects.pixel_code import PixelSample
from clipflow.core.contracts.effects.transform import MotionTileSample, TransformSample
from clipflow.core.contracts.mask import MaskSample
from clipflow.picture.rendering.raster.blend import encode_rgb, hex_color, straight_rgb
from clipflow.picture.rendering.raster.blurs import (
    chromatic_aberration,
    directional_blur,
    soften,
    zoom_blur,
)
from clipflow.picture.rendering.raster.draw_lights import light_layer
from clipflow.picture.rendering.raster.draw_warps import TILE_BORDERS, transform_matrix
from clipflow.picture.rendering.raster.fields import cached_field, smoothstep


@cached_field
def mask_coverage(mask: MaskSample, width: int, height: int) -> np.ndarray:
    """Compute mask coverage at pixel centers."""
    # Hard and subpixel edges are sensitive to rounding at the inclusion boundary.
    dtype = np.float64 if mask.feather_px < 1 else np.float32
    dx = np.arange(width, dtype=dtype) + 0.5 - mask.x_px
    dy = np.arange(height, dtype=dtype)[:, None] + 0.5 - mask.y_px
    c, s = mask.rotation()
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
    alpha: np.ndarray
    if mask.feather_px:
        t = np.clip(0.5 + distance / mask.feather_px, 0, 1)
        alpha = smoothstep(t)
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
    result = cv2.GaussianBlur(layer, size, sigmaX=a, sigmaY=b)
    # Float32 kernel sums can push opaque pixels just above one.
    np.clip(result[..., 3], 0, 1, out=result[..., 3])
    return result


def _warp(layer: np.ndarray, op: TransformSample, border: int = cv2.BORDER_REFLECT_101) -> np.ndarray:
    """Map pixel centers with bilinear interpolation and the selected edge policy."""
    height, width = layer.shape[:2]
    return cv2.warpAffine(layer, transform_matrix(op), (width, height), borderMode=border)


# Operations that need only the picture and their own sample.
_PLAIN: dict[type, Callable] = {
    TransformSample: _warp,
    MotionTileSample: lambda image, op: _warp(image, op.transform, TILE_BORDERS[op.mode]),
    MaskSample: lambda image, op: image * mask_coverage(op, image.shape[1], image.shape[0])[:, :, None],
    ZoomBlurSample: lambda image, op: zoom_blur(image, op.amount, op.center_x, op.center_y),
    DirectionalBlurSample: lambda image, op: directional_blur(image, op.length, op.angle_deg),
}


def apply_sample(
    image: np.ndarray,
    op: LayerSample,
    *,
    frame: int,
    yuv: bool = False,
    matrix: Literal["bt601", "bt709"] = "bt601",
    progress: float = 0.0,
) -> np.ndarray:
    """Evaluate a typed sample on straight Animation RGB or premultiplied stack data.

    The Animation caller owns clipping, masks and mix. Four-channel operations
    retain the layer's native alpha, border and working-space semantics.
    """
    space = matrix if yuv else "rgb"
    preview = image.shape[2] == 3
    if plain := _PLAIN.get(type(op)):
        return plain(image, op)
    if isinstance(op, AberrationSample):
        return chromatic_aberration(image, op, space)
    if isinstance(op, BlurSample):
        return soften(image, op.sigma_px) if preview else _blur(image, op)
    if isinstance(op, LightSample):
        if preview:
            return np.broadcast_to(hex_color(op.tint or "#FFFFFF"), image.shape)
        return light_layer(image, op, space)
    if isinstance(op, PythonSample):
        alpha = image[..., 3:].clip(0, 1)
        rgba = np.concatenate((straight_rgb(image, space) * alpha, alpha), axis=2)
        if op.effect._render is None:
            raise ValueError("Prepare saved Python effects with a workspace before rendering.")
        result = op.effect._render(op, frame, rgba)
        if not yuv:
            return result
        alpha = result[..., 3:]
        return np.concatenate((encode_rgb(straight_rgb(result, "rgb"), space) * alpha, alpha), axis=2)
    if isinstance(op, PixelSample):
        from clipflow.picture.rendering.pixel.engine import apply_pixel_code

        return apply_pixel_code(image, op, space, time=progress, frame=frame)
    if isinstance(op, float):
        return image * op
    raise TypeError("Unsupported effect sample.")


def render_stack(
    layer: np.ndarray,
    stack: EffectStack,
    frame: int,
    *,
    frame_count: int,
    segment_start: int = 0,
    segment_end: Optional[int] = None,
    yuv: bool = False,
    matrix: Literal["bt601", "bt709"] = "bt601",
) -> np.ndarray:
    """Apply one stack without mutating the input. Identity may share storage.

    Args:
        layer: H×W×4 float32 premultiplied channels with alpha in [0, 1].
        frame: Local output index on the full effect clock.
        frame_count: Duration of the effect in output frames.
        yuv: Interpret color channels as limited-range YUV instead of normalized RGB.
        matrix: Conversion matrix for YUV light effects.
        segment_start: Inclusive shutter boundary on the effect clock.
        segment_end: Exclusive shutter boundary, defaulting to frame_count.
    """
    if layer.ndim != 3 or layer.shape[2] != 4 or layer.dtype != np.float32 or not layer.size:
        raise ValueError("Expected a nonempty float32 four-channel layer.")
    height, width = layer.shape[:2]
    end = frame_count if segment_end is None else segment_end
    if (
        any(type(v) is not int for v in (segment_start, frame, end, frame_count))
        or not 0 <= segment_start <= frame < end <= frame_count
    ):
        raise ValueError("Invalid effect frame or shutter segment.")
    poses = stack.motion_blur.sample_frames(frame - segment_start, frame_count=end - segment_start)
    total: Any = None
    for pose in poses:
        image = layer
        for op in stack.sample(
            frame / frame_count,
            width=width,
            height=height,
            transform_progress=(segment_start + pose) / frame_count,
            frame_count=frame_count,
        ):
            image = apply_sample(
                image, op, frame=frame, yuv=yuv, matrix=matrix,
                progress=frame / frame_count,
            )
        if len(poses) == 1:
            return image
        total = image if total is None else total + image
    return total / len(poses)
