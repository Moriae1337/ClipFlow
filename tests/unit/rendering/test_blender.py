"""Check Blender command construction and version detection."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from clipflow.rendering.blender import (
    blender_command,
    probe_blender,
)


def test_background_command():
    executable = Path("Blender 5.1/blender.exe")

    assert blender_command(executable) == [
        str(executable),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "1",
    ]


@patch("clipflow.rendering.blender.subprocess.run")
def test_blender_version(run):
    run.return_value.stdout = (
        "Blender 5.1.2\n"
        "CLIPFLOW_BLENDER=5.1.2\n"
        "Blender quit\n"
    )

    assert probe_blender(Path("blender.exe")) == "5.1.2"


@patch("clipflow.rendering.blender.subprocess.run")
def test_missing_version(run):
    run.return_value.stdout = "Blender quit\n"

    with pytest.raises(RuntimeError):
        probe_blender(Path("blender.exe"))


@patch("clipflow.rendering.blender.subprocess.run")
def test_blender_failure(run):
    run.side_effect = subprocess.CalledProcessError(1, "blender")

    with pytest.raises(subprocess.CalledProcessError):
        probe_blender(Path("blender.exe"))
