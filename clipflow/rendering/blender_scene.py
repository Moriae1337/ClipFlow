"""Run a fixed Blender inspection or edit operation without interpolating user code."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from clipflow.rendering.blender import blender_command

SCENE_RUNTIME = Path(__file__).with_name("blender_scene_runtime.py")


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
        result = subprocess.run(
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
