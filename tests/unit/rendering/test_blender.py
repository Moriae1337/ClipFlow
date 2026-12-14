"""Check Blender command construction and version detection."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from clipflow.rendering.blender import (
    blender_command,
    blender_render_command,
    probe_blender,
    render_blender,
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


@pytest.fixture
def blender_scene(tmp_path):
    scene = tmp_path / "scene"
    scene.mkdir()

    executable = tmp_path / "blender.exe"
    script = scene / "scene.py"
    parameters = scene / "parameters.json"
    output = tmp_path / "renders"

    executable.touch()
    script.touch()
    parameters.write_text("{}", encoding="utf-8")
    output.mkdir()

    return {
        "executable": executable,
        "script": script,
        "parameters": parameters,
        "output_root": output,
    }


def test_untrusted_blender_scene(blender_scene):
    with pytest.raises(PermissionError):
        render_blender(**blender_scene)


@patch("clipflow.rendering.blender.subprocess.run")
def test_blender_render(run, blender_scene):
    run.return_value.returncode = 0

    first = render_blender(**blender_scene, trusted=True)
    second = render_blender(**blender_scene, trusted=True)

    assert first.is_dir()
    assert second.is_dir()
    assert first != second
    assert run.call_count == 2


@patch("clipflow.rendering.blender.subprocess.run")
def test_blender_timeout(run, blender_scene):
    run.side_effect = subprocess.TimeoutExpired("blender", 10)

    with pytest.raises(TimeoutError, match="10 seconds"):
        render_blender(
            **blender_scene, trusted=True, timeout=10,
        )


@patch("clipflow.rendering.blender.subprocess.run")
def test_blender_script_error(run, blender_scene):
    def fail(command, **kwargs):
        kwargs["stdout"].write(b"AttributeError: invalid property")
        return subprocess.CompletedProcess(command, 1)

    run.side_effect = fail

    with pytest.raises(RuntimeError, match="invalid property"):
        render_blender(**blender_scene, trusted=True)


@pytest.mark.parametrize("timeout", [0, -1, True, 1.5])
def test_invalid_blender_timeout(blender_scene, timeout):
    with pytest.raises(ValueError):
        render_blender(
            **blender_scene, trusted=True, timeout=timeout,
        )


def test_blender_output_inside_scene(blender_scene):
    blender_scene["output_root"] = blender_scene["script"].parent

    with pytest.raises(ValueError, match="outside"):
        render_blender(**blender_scene, trusted=True)
