"""Check Blender command construction and version detection."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from clipflow.rendering.blender import (
    blender_command,
    blender_render_command,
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


def test_blender_final_command():
    executable = Path("Blender 5.1/blender.exe")

    command = blender_render_command(
        executable,
        Path("scene.py"),
        Path("parameters.json"),
        Path("output"),
    )

    assert command == [
        *blender_command(executable),
        "--python",
        "scene.py",
        "--",
        "--parameters",
        "parameters.json",
        "--output",
        "output",
        "--mode",
        "final",
    ]


def test_blender_preview_frame():
    command = blender_render_command(
        Path("blender.exe"),
        Path("scene.py"),
        Path("parameters.json"),
        Path("output"),
        mode="preview",
        frame=52,
    )

    assert command[-4:] == [
        "--mode", "preview", "--frame", "52",
    ]


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "invalid"},
        {"mode": "final", "frame": 52},
        {"mode": "preview", "frame": 0},
        {"mode": "preview", "frame": -1},
        {"mode": "preview", "frame": True},
        {"mode": "preview", "frame": 1.5},
    ],
)
def test_invalid_blender_render_options(options):
    with pytest.raises(ValueError):
        blender_render_command(
            Path("blender.exe"),
            Path("scene.py"),
            Path("parameters.json"),
            Path("output"),
            **options,
        )
