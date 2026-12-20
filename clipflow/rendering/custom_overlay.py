"""Validate trusted overlay generators and encode standalone draft layers."""

import os
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

import numpy as np
from PIL import Image

from clipflow.contracts.custom_vfx import GenerateOverlay, VFXContext, VFXParams
from clipflow.rendering.custom_vfx import validate_vfx_frame
from clipflow.rendering.graphics_video import assemble_graphics_video

_P = TypeVar("_P", bound=VFXParams)


def render_overlay_frame(render: GenerateOverlay[_P], context: VFXContext, params: _P) -> np.ndarray:
    """Return an isolated premultiplied frame after checking controls and output."""
    if not isinstance(context, VFXContext) or not isinstance(params, VFXParams):
        raise TypeError("Expected VFXContext and VFXParams.")
    controls = type(params).model_validate_json(params.model_dump_json())
    if controls != params:
        raise ValueError("Overlay settings did not survive a JSON round trip.")
    ctx = context.model_copy()
    result = render(ctx, controls)
    if controls != params or ctx != context:
        raise ValueError("Overlay generator mutated its inputs.")
    validate_vfx_frame(result, context, "Generated overlay")
    return result.copy()


def check_custom_overlay(render: GenerateOverlay[_P], context: VFXContext, params: _P) -> np.ndarray:
    """Probe a trusted generator for replay after out-of-order sampling."""
    first = render_overlay_frame(render, context, params)
    for index in dict.fromkeys((context.frame_count - 1, 0)):
        if index != context.frame:
            render_overlay_frame(render, context.model_copy(update={"frame": index}), params)
    if not np.array_equal(first, render_overlay_frame(render, context, params)):
        raise ValueError("Overlay changed when revisiting the same frame.")
    return first


def _write_png(pixels: np.ndarray, path: Path) -> None:
    """Convert detached pixels to straight alpha at the graphics file boundary."""
    alpha = pixels[..., 3:]
    rgb = pixels[..., :3]
    np.divide(rgb, alpha, out=rgb, where=alpha > 0)
    pixels[alpha[..., 0] <= 0.5 / 255] = 0
    image = np.rint(pixels.clip(0, 1) * 255).astype(np.uint8)
    Image.fromarray(image).save(path, compress_level=1)


def render_overlay_draft(
    render: GenerateOverlay[_P],
    params: _P,
    output: str | Path,
    *,
    width: int,
    height: int,
    fps: int | Fraction,
    frame_count: int,
    timeout: int = 300,
) -> Path:
    """Render a trusted generator to a new silent MOV or single-frame PNG.

    :param fps: Exact playback rate in frames per second, from 1 to 240.
    :param timeout: Maximum seconds for the MOV encoder, excluding frame generation.
    :raises FileExistsError: If another draft already owns the output path.
    """
    path = Path(output)
    suffix = path.suffix.lower()
    if suffix not in (".png", ".mov") or (suffix == ".png" and frame_count != 1):
        raise ValueError("Use a MOV or a single-frame PNG.")
    if isinstance(fps, bool) or not isinstance(fps, (int, Fraction)) or not 1 <= fps <= 240:
        raise ValueError("Use an integer or Fraction frame rate from 1 to 240.")
    if type(timeout) is not int or timeout < 1:
        raise ValueError("Expected a positive timeout in seconds.")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    ctx = VFXContext(width=width, height=height, fps=float(fps), frame=0, frame_count=frame_count)
    mid = frame_count // 2
    probe = check_custom_overlay(render, ctx.model_copy(update={"frame": mid}), params)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        work = Path(folder)
        for i in range(frame_count):
            pixels = (
                probe
                if i == mid
                else render_overlay_frame(render, ctx.model_copy(update={"frame": i}), params)
            )
            staged = work / f"frame_{i + 1:06d}.png"
            _write_png(pixels, staged)
        if suffix == ".mov":
            staged = assemble_graphics_video(work, work / "overlay.mov", Fraction(fps), timeout)
        # Windows rename refuses an existing destination and works without hard-link privileges.
        if os.name == "nt":
            staged.rename(path)
        else:
            os.link(staged, path)
    return path
