"""Check what Blender produced: PNG frames, their transparency and the saved scene's settings."""

import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional, Sequence

from PIL import Image

from clipflow.core import processes
from clipflow.picture.blender.executable import blender_command


def check_grid(width: int, height: int, duration_frames: int) -> None:
    """Require a positive whole-number canvas and duration."""
    for value in (width, height, duration_frames):
        if type(value) is not int or value < 1:
            raise ValueError("Expected positive dimensions and duration")


def check_preview_frames(frames: tuple[int, ...], duration_frames: Optional[int] = None) -> None:
    """Require 1-16 distinct one-based frames within the duration when known."""
    if not 1 <= len(frames) <= 16:
        raise ValueError("Expected 1 to 16 preview frames")

    for i in frames:
        if type(i) is not int or i < 1 or (duration_frames is not None and i > duration_frames):
            if duration_frames is None:
                raise ValueError("Expected positive frame numbers")
            raise ValueError("Preview frame outside scene duration")

    if len(set(frames)) != len(frames):
        raise ValueError("Duplicate preview frames")


def _alpha_range(path: Path, size: tuple[int, int], require_transparency: bool) -> tuple[int, int]:
    """Read one still PNG of the expected size and return its lowest and highest alpha."""
    name = path.name
    try:
        with Image.open(path, formats=("PNG",)) as image:
            if getattr(image, "is_animated", False):
                raise ValueError(f"Animated PNG: {name}")
            if image.size != size:
                raise ValueError(f"Unexpected size in {name}: {image.size}")
            image.load()
            if require_transparency and image.mode != "RGBA":
                raise ValueError(f"Missing RGBA channel: {name}")
            extrema: Any = image.convert("RGBA").getchannel("A").getextrema()
            return extrema
    except OSError as exc:
        raise ValueError(f"Unreadable frame: {name}") from exc


def validate_blender_frames(
    output: Path,
    *,
    width: int,
    height: int,
    duration_frames: int,
    require_transparency: bool = False,
    preview_frames: Optional[tuple[int, ...]] = None,
) -> dict:
    """Validate Blender PNG frames against the requested canvas.

    Returns:
        Verified frame count and observed alpha properties.
    """
    check_grid(width, height, duration_frames)

    if preview_frames is not None:
        check_preview_frames(preview_frames, duration_frames)

    frames = output / "frames"

    if not frames.is_dir():
        raise FileNotFoundError(frames)

    if preview_frames is not None:
        indices: Sequence[int] = preview_frames
    else:
        indices = range(1, duration_frames + 1)

    expected = {f"frame_{i:06d}.png" for i in indices}
    actual = {
        path.name for path in frames.iterdir()
        if path.suffix.lower() == ".png"
    }

    missing = expected - actual
    if missing:
        raise ValueError(f"Missing frame: {min(missing)}")

    extra = actual - expected
    if extra:
        raise ValueError(f"Unexpected frame: {min(extra)}")

    transparent = visible = False
    for name in sorted(expected):
        low, high = _alpha_range(frames / name, (width, height), require_transparency)
        transparent |= low < 255
        visible |= high > 0

    if require_transparency and not transparent:
        raise ValueError("No transparency detected")

    if not visible:
        raise ValueError("All rendered frames are invisible")

    return {
        "width": width,
        "height": height,
        "frame_count": len(expected),
        "transparent": transparent,
        "visible": visible,
    }


_SCENE_PROBE = """
import bpy
import json

scene = bpy.context.scene
render = scene.render

data = {
    "engine_version": bpy.app.version_string,
    "absolute_assets": [p for p in bpy.utils.blend_paths(packed=False) if not p.startswith("//")],
    "filepath": bpy.data.filepath,
    "camera": scene.camera.name if scene.camera else None,
    "camera_type": scene.camera.type if scene.camera else None,
    "frame_start": scene.frame_start,
    "frame_end": scene.frame_end,
    "frame_step": scene.frame_step,
    "fps": render.fps,
    "fps_base": render.fps_base,
    "width": render.resolution_x * render.resolution_percentage // 100,
    "height": render.resolution_y * render.resolution_percentage // 100,
    "assets": sorted(set(bpy.utils.blend_paths(
        absolute=True, packed=False,
    ))),
}

print("CLIPFLOW_SCENE=" + json.dumps(data))
"""


def probe_blender_scene(
    executable: Path,
    scene: Path,
) -> dict:
    """Read scene metadata without rendering or saving the file."""
    scene = scene.resolve(strict=True)

    if scene.suffix.lower() != ".blend" or not scene.is_file():
        raise ValueError("Expected a Blender scene file")

    command = [
        *blender_command(executable),
        str(scene),
        "--python-expr",
        _SCENE_PROBE,
    ]

    result = processes.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=True,
        creationflags=processes.HIDDEN,
    )

    for line in result.stdout.splitlines():
        if line.startswith("CLIPFLOW_SCENE="):
            data = json.loads(line.split("=", 1)[1])

            if Path(data["filepath"]).resolve() != scene:
                raise RuntimeError("Unexpected Blender scene loaded")

            return data

    raise RuntimeError("Blender did not report scene metadata")


def validate_blender_scene(
    data: dict,
    *,
    width: int,
    height: int,
    fps: Fraction,
    duration_frames: int,
) -> dict:
    """Validate a Blender scene against the requested frame grid."""
    if not data["camera"] or data["camera_type"] != "CAMERA":
        raise ValueError("Missing active camera")

    if (data["width"], data["height"]) != (width, height):
        raise ValueError("Unexpected Blender scene resolution")

    if data["frame_start"] != 1:
        raise ValueError("Expected Blender scene to start at frame 1")

    if data["frame_end"] != duration_frames:
        raise ValueError("Unexpected Blender scene duration")

    if data["frame_step"] != 1:
        raise ValueError("Expected consecutive Blender frames")

    if data["fps_base"] <= 0:
        raise ValueError("Invalid Blender FPS base")

    actual_fps = data["fps"] / data["fps_base"]

    if not math.isclose(
        actual_fps, float(fps), rel_tol=1e-7, abs_tol=1e-6,
    ):
        raise ValueError("Unexpected Blender frame rate")

    missing = [
        path for path in data["assets"]
        if not Path(path).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing Blender asset: {missing[0]}"
        )

    return {
        "camera": data["camera"],
        "width": width,
        "height": height,
        "fps": str(fps),
        "duration_frames": duration_frames,
        "external_assets": data["assets"],
    }
