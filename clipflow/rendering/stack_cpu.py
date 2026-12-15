"""Evaluate sampled effects on premultiplied float32 layers with OpenCV."""

from collections import Counter
from math import ceil, cos, radians, sin
from typing import Literal, Optional

import cv2
import numpy as np

from clipflow.contracts.bezier_warp import BezierWarpSample
from clipflow.contracts.blur import BlurSample
from clipflow.contracts.chromatic_aberration import AberrationSample
from clipflow.contracts.compositing import sample_strength
from clipflow.contracts.corner_pin import CornerPinSample
from clipflow.contracts.effect_stack import (
    ApplyNode,
    BoxBlurSample,
    BulgeSample,
    CameraLensBlurSample,
    CompoundBlurSample,
    DirectionalBlurSample,
    DisplacementSample,
    EffectStack,
    GraphSample,
    LayerSample,
    MirrorSample,
    MotionTileSample,
    OpticsSample,
    RippleSample,
    SharpenSample,
    SpinBlurSample,
    TwirlSample,
    ZoomBlurSample,
    sample_leaf,
)
from clipflow.contracts.fractal_noise import NoiseSample
from clipflow.contracts.generators import GeneratorSample
from clipflow.contracts.lens_flare import FlareSample
from clipflow.contracts.light_effects import LightSample
from clipflow.contracts.light_leaks import LeakSample
from clipflow.contracts.light_rays import RaySample
from clipflow.contracts.light_sweep import SweepSample
from clipflow.contracts.mask import MaskSample
from clipflow.contracts.mesh_warp import MeshSample
from clipflow.contracts.polar_coordinates import PolarSample
from clipflow.contracts.stylization import StyleSample
from clipflow.contracts.transform import TransformSample
from clipflow.rendering.bezier_warp import bezier_warp
from clipflow.rendering.box import box_blur
from clipflow.rendering.bulge import bulge
from clipflow.rendering.chromatic_aberration import chromatic_aberration
from clipflow.rendering.corner_pin import corner_pin
from clipflow.rendering.directional import directional_blur
from clipflow.rendering.displace import MapReader, displace
from clipflow.rendering.fractal_noise import noise_field, texture
from clipflow.rendering.generators import generate
from clipflow.rendering.layer_merge import merge_layer
from clipflow.rendering.lens import camera_lens_blur
from clipflow.rendering.lens_flare import lens_flare
from clipflow.rendering.light_effects import process_light
from clipflow.rendering.light_layer import light_layer
from clipflow.rendering.light_leaks import light_leaks
from clipflow.rendering.light_rays import light_rays
from clipflow.rendering.light_sweep import light_sweep
from clipflow.rendering.mesh_warp import mesh_warp
from clipflow.rendering.mirror import mirror
from clipflow.rendering.optics import optics_compensation
from clipflow.rendering.polar_coordinates import polar_coordinates
from clipflow.rendering.ripple import ripple
from clipflow.rendering.sharpen import sharpen, soften
from clipflow.rendering.spin import spin_blur
from clipflow.rendering.stylization import stylize
from clipflow.rendering.twirl import twirl
from clipflow.rendering.zoom import zoom_blur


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
    result = cv2.GaussianBlur(layer, size, sigmaX=a, sigmaY=b)
    # Float32 kernel sums can push opaque pixels just above one.
    np.clip(result[..., 3], 0, 1, out=result[..., 3])
    return result


def _compound_blur(layer: np.ndarray, op: CompoundBlurSample, *, rgb_luma: bool) -> np.ndarray:
    """Interpolate neighboring Gaussian levels at each output pixel."""
    if not op.max_sigma_px:
        return layer
    if isinstance(op.blur_map, NoiseSample):
        levels = noise_field(op.blur_map, layer.shape[1], layer.shape[0])
    elif isinstance(op.blur_map, MaskSample):
        levels = mask_coverage(op.blur_map, layer.shape[1], layer.shape[0])
    else:
        alpha = layer[..., 3]
        if rgb_luma:
            luma = layer[..., :3] @ np.float32([0.2126, 0.7152, 0.0722])
            levels = np.divide(luma, alpha, out=np.zeros_like(alpha), where=alpha > 0)
            np.clip(levels, 0, 1, out=levels)
        else:
            # Legacy callers provide YUV levels even when texture generation is disabled.
            levels = np.full_like(alpha, 16)
            np.divide(layer[..., 0], alpha, out=levels, where=alpha > 0)
            levels = np.clip((levels - 16) / 219, 0, 1)
        if op.blur_map == "inverted_luma":
            levels = 1 - levels

    # Use more levels near focus. Map Gaussian strength to a fractional level index.
    knots = (0, 1/32, 1/16, 1/8, 1/4, 3/8, 1/2, 3/4, 1)
    if not levels.any():
        return layer
    if levels.min() == 1:
        return _blur(layer, BlurSample(op.max_sigma_px, op.max_sigma_px, 0))
    position = np.interp(levels, knots, range(len(knots))).astype(np.float32)
    out = np.zeros_like(layer)
    for i, fraction in enumerate(knots):
        weights = np.maximum(1 - np.abs(position - i), 0)
        if not weights.any():
            continue
        sigma = op.max_sigma_px * fraction
        blurred = _blur(layer, BlurSample(sigma, sigma, 0))
        # Bound temporary storage and skip rows outside the active map band.
        for start in range(0, layer.shape[0], 128):
            rows = slice(start, start + 128)
            if weights[rows].any():
                out[rows] += blurred[rows] * weights[rows, :, None]
        del blurred
    return out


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


def _graph(image, op: GraphSample, *, frame, scope, maps, yuv, matrix, rgb_luma):
    """Keep branch outputs only through their last use in this shutter pose."""
    nodes = op.graph.resolved_nodes(op.progress, op.transform_progress, frame_count=op.frame_count)
    remaining = Counter(key for node in nodes for key in node.inputs)
    cache = {"input": image}
    height, width = image.shape[:2]
    for node in nodes:
        if isinstance(node, ApplyNode):
            leaf = sample_leaf(node.effect, op.progress, width, height, op.transform_progress)
            result = apply_sample(
                cache[node.source], leaf, frame=frame, scope=scope, maps=maps,
                yuv=yuv, matrix=matrix, rgb_luma=rgb_luma,
            )
        else:
            opacity = sample_strength(node.opacity, op.progress)
            result = cache[node.background].copy()
            if opacity:
                top = cache[node.foreground]
                merge_layer(
                    result, top if opacity == 1 else top * opacity,
                    blend_mode=node.blend_mode, space=matrix if yuv else "rgb",
                )
                del top
        cache[node.id] = result
        for key in node.inputs:
            remaining[key] -= 1
            if not remaining[key]:
                del cache[key]
    return cache[nodes[-1].id]


def apply_sample(
    image: np.ndarray,
    op: LayerSample,
    *,
    frame: int,
    scope: int,
    maps: Optional[MapReader] = None,
    yuv: bool = False,
    matrix: Literal["bt601", "bt709"] = "bt601",
    rgb_luma: bool = False,
) -> np.ndarray:
    """Evaluate a typed sample on straight Animation RGB or premultiplied stack data.

    The Animation caller owns clipping, masks and mix. Four-channel operations
    retain the layer's native alpha, border and working-space semantics.
    """
    height, width = image.shape[:2]
    preview = image.shape[2] == 3
    if isinstance(op, GraphSample):
        return _graph(
            image, op, frame=frame, scope=scope, maps=maps, yuv=yuv, matrix=matrix, rgb_luma=rgb_luma,
        )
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
        return soften(image, op.sigma_px) if preview else _blur(image, op)
    elif isinstance(op, DirectionalBlurSample):
        return directional_blur(image, op.length, op.angle_deg)
    elif isinstance(op, ZoomBlurSample):
        return zoom_blur(image, op.amount, op.center_x, op.center_y)
    elif isinstance(op, MirrorSample):
        return mirror(image, op)
    elif isinstance(op, MeshSample):
        return mesh_warp(image, op)
    elif isinstance(op, PolarSample):
        return polar_coordinates(image, op)
    elif isinstance(op, BezierWarpSample):
        return bezier_warp(image, op)
    elif isinstance(op, CornerPinSample):
        return corner_pin(image, op)
    elif isinstance(op, OpticsSample):
        return optics_compensation(image, op)
    elif isinstance(op, RippleSample):
        return ripple(image, op)
    elif isinstance(op, BulgeSample):
        return bulge(image, op)
    elif isinstance(op, TwirlSample):
        return twirl(image, op)
    elif isinstance(op, SpinBlurSample):
        return spin_blur(image, op.angle_deg, op.center_x, op.center_y)
    elif isinstance(op, SharpenSample):
        return sharpen(image, op.radius, op.amount)
    elif isinstance(op, CameraLensBlurSample):
        return camera_lens_blur(image, op.radius_px, op.blades, op.rotation_deg)
    elif isinstance(op, CompoundBlurSample):
        return _compound_blur(image, op, rgb_luma=rgb_luma)
    elif isinstance(op, BoxBlurSample):
        return box_blur(image, op.radius_x_px, op.radius_y_px, op.passes)
    elif isinstance(op, DisplacementSample):
        if op.noise is not None or op.wave is not None:
            return displace(image, op, None)
        elif maps is not None:
            return displace(image, op, maps.read(scope, op, frame))
        else:
            raise ValueError("Displacement requires a map reader.")
    elif isinstance(op, AberrationSample):
        return chromatic_aberration(image, op, matrix if yuv else "rgb")
    elif isinstance(op, RaySample):
        return light_rays(image, op, matrix if yuv else "rgb")
    elif isinstance(op, SweepSample):
        return light_sweep(image, op, matrix if yuv else "rgb")
    elif isinstance(op, FlareSample):
        return lens_flare(image, op, matrix if yuv else "rgb")
    elif isinstance(op, LeakSample):
        return light_leaks(image, op, matrix if yuv else "rgb")
    elif isinstance(op, LightSample):
        if preview:
            return process_light(image, op.kind, op.params, op.tint)
        return light_layer(image, op, matrix if yuv else "rgb")
    elif isinstance(op, GeneratorSample):
        return generate(image, op, matrix if yuv else "rgb")
    elif isinstance(op, StyleSample):
        return stylize(image, op, matrix if yuv else "rgb")
    elif isinstance(op, NoiseSample):
        return texture(image, op, yuv=yuv)
    elif isinstance(op, float):
        return image * op
    else:
        raise TypeError("Unsupported effect sample.")


def render_stack(
    layer: np.ndarray,
    stack: EffectStack,
    frame: int,
    *,
    frame_count: int,
    segment_start: int = 0,
    segment_end: Optional[int] = None,
    maps: Optional[MapReader] = None,
    yuv: bool = False,
    matrix: Literal["bt601", "bt709"] = "bt601",
    rgb_luma: bool = False,
) -> np.ndarray:
    """Apply one stack without mutating the input. Identity may share storage.

    :param layer: H×W×4 float32 premultiplied channels with alpha in [0, 1].
    :param frame: Local output index on the full effect clock.
    :param frame_count: Duration of the effect in output frames.
    :param yuv: Use limited-range YUV for textures and light effects.
    :param matrix: Conversion matrix for YUV light effects.
    :param rgb_luma: Use normalized RGB luma for compound blur in a mixed program.
    :param maps: Render-local source for frame-indexed displacement maps.
    :param segment_start: Inclusive shutter boundary on the effect clock.
    :param segment_end: Exclusive shutter boundary, defaulting to frame_count.
    """
    if yuv and rgb_luma:
        raise ValueError("RGB luma requires an RGB layer.")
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
    total = None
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
                image, op, frame=frame, scope=id(stack), maps=maps, yuv=yuv, matrix=matrix,
                rgb_luma=rgb_luma,
            )
        if len(poses) == 1:
            return image
        total = image if total is None else total + image
    return total / len(poses)
