"""Run trusted Blender operations in background mode."""

import subprocess
from pathlib import Path
from typing import Literal, Optional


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
