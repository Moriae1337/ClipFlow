"""Run trusted Blender operations in background mode."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal, Optional
from uuid import uuid4

from PIL import Image


def blender_command(executable: Path) -> list[str]:
    """Build a background Blender command."""
    return [
        str(executable),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "1",
    ]


def blender_render_command(
    executable: Path,
    script: Path,
    parameters: Path,
    output: Path,
    mode: Literal["preview", "final"] = "final",
    frame: Optional[int] = None,
) -> list[str]:
    """Build a Blender scene render command without executing it.

    :param frame: One-based scene frame for a single-frame preview.
    """
    if mode not in ("preview", "final"):
        raise ValueError("Unsupported Blender render mode")

    if frame is not None:
        if type(frame) is not int or frame < 1:
            raise ValueError("Expected a positive frame number")
        if mode != "preview":
            raise ValueError("Single frames require preview mode")

    command = [
        *blender_command(executable),
        "--python",
        str(script),
        "--",
        "--parameters",
        str(parameters),
        "--output",
        str(output),
        "--mode",
        mode,
    ]

    if frame is not None:
        command.extend(["--frame", str(frame)])

    return command


def probe_blender(executable: Path) -> str:
    """Check Blender's embedded Python and return its version."""
    command = [
        *blender_command(executable),
        "--python-expr",
        "import bpy\nprint('CLIPFLOW_BLENDER=' + bpy.app.version_string)",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )

    for line in result.stdout.splitlines():
        if line.startswith("CLIPFLOW_BLENDER="):
            return line.split("=", 1)[1]

    raise RuntimeError("Blender did not report its version")


def render_blender(
    *,
    executable: Path,
    script: Path,
    parameters: Path,
    output_root: Path,
    mode: Literal["preview", "final"] = "final",
    frame: Optional[int] = None,
    trusted: bool = False,
    timeout: int = 1800,
) -> Path:
    """Run a trusted Blender script in a fresh output directory.

    :param timeout: Maximum execution time in seconds.
    :returns: Output directory pending media validation.
    """
    if trusted is not True:
        raise PermissionError("Only render trusted Blender scripts")

    if type(timeout) is not int or timeout < 1:
        raise ValueError("Expected a positive timeout in seconds")

    executable = executable.resolve(strict=True)
    script = script.resolve(strict=True)
    parameters = parameters.resolve(strict=True)
    output_root = output_root.resolve(strict=True)

    for path in (executable, script, parameters):
        if not path.is_file():
            raise FileNotFoundError(path)

    if script.suffix.lower() != ".py":
        raise ValueError("Expected a Blender Python script")

    if parameters.suffix.lower() != ".json":
        raise ValueError("Expected a JSON parameters file")

    if output_root.is_relative_to(script.parent):
        raise ValueError("Keep render output outside the scene directory")

    work = output_root / ("blender-" + uuid4().hex)

    command = blender_render_command(
        executable, script, parameters, work, mode, frame,
    )

    work.mkdir()

    with TemporaryFile() as log:
        try:
            result = subprocess.run(
                command,
                cwd=script.parent,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                creationflags=(
                    subprocess.CREATE_NO_WINDOW
                    if os.name == "nt" else 0
                ),
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"Blender exceeded {timeout} seconds"
            ) from exc

        if result.returncode:
            log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
            detail = log.read(4096).decode(errors="replace").strip()
            raise RuntimeError(
                f"Blender failed ({result.returncode}): {detail}"
            )

    return work


def validate_blender_frames(
    output: Path,
    *,
    width: int,
    height: int,
    duration_frames: int,
    frame: Optional[int] = None,
    require_transparency: bool = False,
) -> dict:
    """Validate Blender PNG frames against the requested canvas.

    :param frame: One-based frame for a single-frame preview.
    :returns: Verified frame count and observed alpha properties.
    """
    for value in (width, height, duration_frames):
        if type(value) is not int or value < 1:
            raise ValueError("Expected positive dimensions and duration")

    if frame is not None:
        if type(frame) is not int or not 1 <= frame <= duration_frames:
            raise ValueError("Preview frame outside scene duration")

    frames = output / "frames"

    if not frames.is_dir():
        raise FileNotFoundError(frames)

    indices = (
        [frame] if frame is not None
        else range(1, duration_frames + 1)
    )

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

    transparent = False
    visible = False

    for name in sorted(expected):
        path = frames / name

        try:
            with Image.open(path, formats=("PNG",)) as image:
                if image.is_animated:
                    raise ValueError(f"Animated PNG: {name}")

                if image.size != (width, height):
                    raise ValueError(
                        f"Unexpected size in {name}: {image.size}"
                    )

                image.load()

                if require_transparency and image.mode != "RGBA":
                    raise ValueError(f"Missing RGBA channel: {name}")

                alpha = image.convert("RGBA").getchannel("A")
                low, high = alpha.getextrema()

                transparent |= low < 255
                visible |= high > 0

        except OSError as exc:
            raise ValueError(f"Unreadable frame: {name}") from exc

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
