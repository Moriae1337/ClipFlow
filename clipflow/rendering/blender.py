"""Run trusted Blender operations in background mode."""

import subprocess
from pathlib import Path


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
