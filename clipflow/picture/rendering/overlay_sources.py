"""Stream one fitted overlay and probe rendered graphics alpha."""

from __future__ import annotations

import subprocess
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from math import ceil
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from PIL import Image

from clipflow.core import processes
from clipflow.picture.rendering.raster.stack_cpu import render_stack
from clipflow.picture.rendering.stream_info import probe_stream


def _fit(width: int, height: int, width_out, height_out, still: bool) -> tuple[int, int]:
    scale = min(width_out / width, height_out / height)
    if still:
        scale = min(scale, 1)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _canvas(pixels: np.ndarray, width_out, height_out) -> np.ndarray:
    """Center straight source pixels on a transparent premultiplied canvas."""
    height, width = pixels.shape[:2]
    left, top = (width_out - width) // 2, (height_out - height) // 2
    result = np.zeros((height_out, width_out, 4), dtype=np.float32)
    region = result[top : top + height, left : left + width]
    np.multiply(pixels, np.float32(1 / 255), out=region)
    region[..., :3] *= region[..., 3:]
    return result


def overlay_metadata(path: Path) -> dict:
    """Reject unhandled orientations and color transfers before a preview."""
    if path.suffix.lower() == ".png":
        with Image.open(path, formats=("PNG",)) as png:
            if getattr(png, "is_animated", False):
                raise ValueError("Use a static PNG or video, not an animated PNG")
            return {"width": png.width, "height": png.height}
    stream = probe_stream(path)
    if stream.get("sample_aspect_ratio", "1:1") not in ("1:1", "0:1", "N/A") or any(
        item.get("rotation", 0) for item in stream.get("side_data_list", [])
    ):
        raise ValueError("Normalize overlay rotation and pixel aspect first")
    if stream.get("color_transfer") not in (None, "unknown", "unspecified", "bt709", "iec61966-2-1"):
        raise ValueError("Expected an SDR overlay; convert the transfer function before preview")
    if any(k.lower() == "alpha_mode" and v == "1" for k, v in stream.get("tags", {}).items()):
        raise ValueError("Convert tagged WebM alpha to a straight-alpha MOV before preview")
    if stream.get("color_primaries") == "bt2020":
        if stream.get("color_space") != "bt2020nc" or stream.get("color_transfer") != "bt709":
            raise ValueError("Expected fully tagged BT.2020 SDR or BT.709")
        if stream["pix_fmt"].startswith(("yuva", "gbrap")):
            raise ValueError("Convert wide-gamut alpha footage to BT.709 first")
    return stream


def sample_source_alpha(path, width, height, fps, count):
    """Read at most eight alpha planes from a rendered graphics file."""
    indices = np.linspace(0, count - 1, min(8, count), dtype=int).tolist()
    planes = _decode(path, overlay_metadata(path), width, height, fps, 0, len(indices), alpha_frames=indices)
    return tuple(int(np.min(np.frombuffer(raw, np.uint8))) for raw in planes)


@contextmanager
def overlay_reader(path, rate, width, height, count, position, mode, opacity, effects):
    """Blend one overlay into increasing float RGB frames starting at local frame zero."""
    from clipflow.picture.rendering.raster.blend import merge_layer

    meta = overlay_metadata(path)
    still = path.suffix.lower() == ".png"
    w, h = _fit(meta["width"], meta["height"], width, height, still)
    with ExitStack() as resources:
        if still:
            if position:
                raise ValueError("A static PNG must start at source time zero")
            with Image.open(path, formats=("PNG",)) as png:
                image = png.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
                canvas = _canvas(np.asarray(image), width, height)
        else:
            if meta.get("duration_ts") is not None:
                duration = Fraction(meta["duration_ts"]) * Fraction(meta["time_base"])
                if count > ceil((duration - Fraction(position).limit_denominator(10**9)) * rate):
                    raise ValueError("Overlay exceeds the source duration")
            frames = _decode(path, meta, w, h, rate, position, count)
            resources.callback(frames.close)

        next_offset = 0

        def process(rgb, offset):
            nonlocal next_offset
            if still:
                pixels = canvas
            else:
                for _ in range(next_offset, offset):
                    next(frames)
                next_offset = offset + 1
                raw = np.frombuffer(next(frames), np.uint8).reshape(h, w, 4)
                pixels = _canvas(raw, width, height)
            if effects:
                pixels = render_stack(pixels, effects, offset, frame_count=count)
            output = np.concatenate((rgb, np.ones_like(rgb[..., :1])), axis=2)
            alpha = opacity.sample(offset / count)
            merge_layer(output, pixels * alpha if alpha != 1 else pixels, blend_mode=mode)
            return output[..., :3]

        yield process, []


def _decode(path, meta, w, h, rate, position, take, *, alpha_frames=None):
    """Read straight RGBA or selected alpha planes."""
    # Never advance to the next input tick when the trim falls between timestamps.
    filters = [
        f"setpts=PTS-STARTPTS-floor({position:.15g}/TB+1e-8)",
        f"fps={rate}:start_time=0:round=up:eof_action=pass",
        "setpts=PTS-STARTPTS",
    ]
    if alpha_frames is not None:
        filters.append("select='" + "+".join(f"eq(n,{i})" for i in alpha_frames) + "'")
    if meta.get("color_primaries") == "bt2020":
        filters.append("colorspace=all=bt709:format=yuv444p")
    filters += [f"scale={w}:{h}", "format=rgba"]
    frame_bytes = w * h * 4
    if alpha_frames is not None:
        filters.append("alphaextract")
        frame_bytes = w * h
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        "-i",
        str(path),
        "-map",
        "0:V:0",
        "-an",
        "-vf",
        ",".join(filters),
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(take),
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with TemporaryFile() as log, processes.popen(command, stdout=subprocess.PIPE, stderr=log) as proc:
        try:
            for _ in range(take):
                raw = proc.stdout.read(frame_bytes)
                if len(raw) != frame_bytes:
                    log.seek(0)
                    raise ValueError(
                        f"Overlay {path.name} ended early or failed to decode: "
                        + log.read(600).decode(errors="replace")
                    )
                yield raw
        finally:
            if proc.poll() is None:
                proc.kill()
