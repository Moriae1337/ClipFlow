"""Cut layers with mattes and remove screen color from their edges."""

from contextlib import closing
from pathlib import Path
from typing import Any, Generator, Optional

import cv2
import numpy as np

from clipflow.core.contracts.effects.compositing import Despill
from clipflow.core.contracts.effects.visual_recipe import TrackMatte
from clipflow.picture.rendering.raster.draw_fractal_noise import noise_field


def _coverage(frame, matte: TrackMatte, width: int, height: int) -> np.ndarray:
    if matte.mode.startswith("alpha") and not any(c.is_alpha for c in frame.format.components):
        raise ValueError("Alpha matte requires a decoded alpha channel. Use luma for opaque media.")
    rgba = frame.to_ndarray(format="rgba").astype(np.float32) / 255
    signal = rgba[..., 3]
    if matte.mode.startswith("luma"):
        signal = signal * (rgba[..., 0] * 0.2126 + rgba[..., 1] * 0.7152 + rgba[..., 2] * 0.0722)
    if signal.shape != (height, width):
        signal = cv2.resize(signal, (width, height), interpolation=cv2.INTER_LINEAR)
    signal = np.clip(signal, 0, 1)
    return 1 - signal if matte.mode.endswith("_inverted") else signal


def decode_map_frames(asset_path: str, start_frame: int) -> Generator[Any, None, None]:
    """Open a local map container and yield decoded pictures from its frame offset."""
    import av

    path = Path(asset_path)
    suffix = path.suffix.lower()
    formats = {
        ".png": "png_pipe",
        ".mov": "mov",
        ".mp4": "mov",
        ".m4v": "mov",
        ".mkv": "matroska",
        ".webm": "matroska",
        ".avi": "avi",
    }
    if suffix not in formats:
        raise ValueError("Expected a PNG or supported video map.")
    with path.open("rb") as data, av.open(data, format=formats[suffix]) as source:
        if not source.streams.video:
            raise ValueError("Missing map video stream.")
        frames = source.decode(video=0)
        for _ in range(start_frame):
            if next(frames, None) is None:
                raise ValueError("Map start_frame exceeds the available video.")
        yield from frames


def matte_frames(matte: TrackMatte, count: int, width: int, height: int) -> Generator[np.ndarray, None, None]:
    """Hold a PNG or consume one decoded video picture per transition frame."""
    if matte.noise is not None:
        for i in range(count):
            sample = matte.noise.sample(i / count, width=width, height=height)
            field = noise_field(sample, width, height)
            yield 1 - field if matte.mode.endswith("_inverted") else field
        return
    assert matte.asset_path is not None  # A matte has either noise or a file.
    with closing(decode_map_frames(matte.asset_path, matte.start_frame)) as frames:
        still = matte.asset_path.lower().endswith(".png")
        signal: Optional[np.ndarray] = None
        for _ in range(count):
            if signal is None or not still:
                frame = next(frames, None)
                if frame is None:
                    raise ValueError("Matte is shorter than the transition window.")
                signal = _coverage(frame, matte, width, height)
            yield signal


def apply_despill(
    image: np.ndarray,
    settings: Despill,
    *,
    strength: float,
    object_alpha: np.ndarray,
    protection: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Correct a validated float32 RGBA layer without mutating source pixels.

    Args:
        object_alpha: Canvas coverage after masks, before presentation opacity.
        protection: Normalized coverage where one fully preserves the source.
    """
    target, other = (1, 2) if settings.screen == "green" else (2, 1)
    # Channel differences scale with alpha, so no division at soft edges is needed.
    excess = image[..., target] - np.maximum(image[..., 0], image[..., other])
    np.maximum(excess, 0, out=excess)
    excess *= strength
    if settings.scope == "edge":
        size = 2 * settings.edge_width_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        excess *= cv2.erode(object_alpha, kernel) < 1
    if protection is not None:
        excess *= 1 - protection
    result = image.copy()
    result[..., target] -= excess
    return result
