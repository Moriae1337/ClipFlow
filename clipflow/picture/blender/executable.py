"""Locate Blender and build its command lines."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from clipflow.core import processes


def blender_path() -> Path:
    """Prefer explicit server configuration over the Windows Steam install."""
    configured = os.environ.get("CLIPFLOW_BLENDER_EXE")
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            raise ValueError("CLIPFLOW_BLENDER_EXE must be an absolute path")
    elif os.name == "nt" and os.environ.get("ProgramFiles(x86)"):
        path = Path(os.environ["ProgramFiles(x86)"]) / "Steam/steamapps/common/Blender/blender.exe"
    else:
        raise ValueError("Set CLIPFLOW_BLENDER_EXE to the Blender executable")
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError("Blender unavailable. Check CLIPFLOW_BLENDER_EXE")
    return path.resolve(strict=True)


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


SCENE_RUNTIME = Path(__file__).with_name("scene_runtime.py")


def run_scene_operation(executable: Path, request: dict) -> dict:
    """Open one approved file and return only the bounded JSON report."""
    with TemporaryDirectory() as folder, TemporaryFile() as log:
        payload = Path(folder) / "input.json"
        report = Path(folder) / "output.json"
        payload.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        command = [
            *blender_command(executable),
            request["blend"],
            "--python",
            str(SCENE_RUNTIME),
            "--",
            "--inspect-request",
            str(payload),
            str(report),
        ]
        result = processes.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if result.returncode or not report.is_file():
            log.seek(max(0, log.seek(0, os.SEEK_END) - 2048))
            raise RuntimeError(f"Blender scene operation failed: {log.read().decode(errors='replace')}")
        if report.stat().st_size > 512 * 1024:
            raise ValueError("Scene page too large. Narrow the search or reduce the limit.")
        return json.loads(report.read_bytes())
