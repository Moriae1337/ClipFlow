"""Run trusted Blender operations in background mode."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal, Optional
from uuid import uuid4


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
