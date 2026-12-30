"""Check Blender command construction and version detection."""

import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from clipflow.picture.blender.blender_checks import (
    probe_blender_scene,
    validate_blender_frames,
    validate_blender_scene,
)
from clipflow.picture.blender.blender_render import (
    blender_render_command,
    collect_finished_frames,
    preview_blender_graphics,
    render_blender,
    render_blender_graphics,
)


def test_blender_preview_frame():
    command = blender_render_command(
        Path("blender.exe"),
        Path("scene.py"),
        Path("parameters.json"),
        Path("output"),
        mode="preview",
        preview_frames=(52,),
    )

    assert command[-4:] == [
        "--mode", "preview", "--frames", "52",
    ]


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


@patch("clipflow.picture.blender.blender_render.subprocess.run")
def test_blender_timeout(run, blender_scene):
    run.side_effect = subprocess.TimeoutExpired("blender", 10)

    with pytest.raises(TimeoutError, match="10 seconds"):
        render_blender(
            **blender_scene, trusted=True, timeout=10,
        )


@patch("clipflow.picture.blender.blender_render.subprocess.run")
def test_blender_script_error(run, blender_scene):
    def fail(command, **kwargs):
        kwargs["stdout"].write(b"AttributeError: invalid property")
        return subprocess.CompletedProcess(command, 1)

    run.side_effect = fail

    with pytest.raises(RuntimeError, match="invalid property"):
        render_blender(**blender_scene, trusted=True)


def test_blender_output_inside_scene(blender_scene):
    blender_scene["output_root"] = blender_scene["script"].parent

    with pytest.raises(ValueError, match="outside"):
        render_blender(**blender_scene, trusted=True)


@pytest.fixture
def rendered_frames(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()

    for index in range(1, 4):
        image = Image.new("RGBA", (64, 36), (255, 200, 0, 128))
        image.save(frames / f"frame_{index:06d}.png")

    return tmp_path


def test_corrupted_blender_frame(rendered_frames):
    path = rendered_frames / "frames/frame_000002.png"
    path.write_bytes(b"invalid PNG")

    with pytest.raises(ValueError, match="Unreadable frame"):
        validate_blender_frames(
            rendered_frames, width=64, height=36, duration_frames=3,
        )


def test_unexpected_blender_frame_size(rendered_frames):
    with pytest.raises(ValueError, match="Unexpected size"):
        validate_blender_frames(
            rendered_frames, width=128, height=72, duration_frames=3,
        )


def test_extra_blender_frame(rendered_frames):
    with pytest.raises(ValueError, match="Unexpected frame"):
        validate_blender_frames(
            rendered_frames, width=64, height=36, duration_frames=2,
        )


@pytest.mark.parametrize(
    "alpha, error",
    [
        (0, "invisible"),
        (255, "No transparency"),
    ],
)
def test_blender_alpha(rendered_frames, alpha, error):
    for path in (rendered_frames / "frames").glob("*.png"):
        Image.new("RGBA", (64, 36), (255, 200, 0, alpha)).save(path)

    with pytest.raises(ValueError, match=error):
        validate_blender_frames(
            rendered_frames,
            width=64,
            height=36,
            duration_frames=3,
            require_transparency=True,
        )


def test_blender_single_preview(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()

    Image.new("RGB", (64, 36)).save(frames / "frame_000052.png")

    result = validate_blender_frames(
        tmp_path, width=64, height=36, duration_frames=120, preview_frames=(52,),
    )

    assert result["frame_count"] == 1


@pytest.fixture
def scene_metadata():
    return {
        "camera": "Camera",
        "camera_type": "CAMERA",
        "frame_start": 1,
        "frame_end": 120,
        "frame_step": 1,
        "fps": 24,
        "fps_base": 1.0,
        "width": 1920,
        "height": 1080,
        "assets": [],
    }


def test_missing_blender_asset(scene_metadata, tmp_path):
    scene_metadata["assets"] = [str(tmp_path / "missing.ttf")]

    with pytest.raises(FileNotFoundError):
        validate_blender_scene(
            scene_metadata,
            width=1920,
            height=1080,
            fps=Fraction(24),
            duration_frames=120,
        )


@patch("clipflow.picture.blender.blender_render.subprocess.run")
def test_probe_blender_scene(run, tmp_path, scene_metadata):
    scene = tmp_path / "scene.blend"
    scene.touch()

    payload = {**scene_metadata, "filepath": str(scene)}
    run.return_value.stdout = (
        "CLIPFLOW_SCENE=" + json.dumps(payload)
    )

    result = probe_blender_scene(Path("blender.exe"), scene)

    assert result == payload


@pytest.fixture
def graphics_request(blender_scene):
    return {
        **blender_scene,
        "width": 1920,
        "height": 1080,
        "fps": Fraction(24),
        "duration_frames": 120,
        "trusted": True,
    }


@patch("clipflow.picture.blender.blender_render._assemble_blender_video")
@patch("clipflow.picture.blender.blender_render.probe_blender_scene")
@patch("clipflow.picture.blender.blender_render.render_blender")
def test_complete_blender_render(
    render, probe, assemble, graphics_request, scene_metadata, tmp_path,
):
    work = tmp_path / "work"
    work.mkdir()

    scene = work / "scene.blend"
    scene.write_bytes(b"scene")

    render.return_value = work
    probe.return_value = scene_metadata
    assemble.return_value = work / "render.mov", True

    result = render_blender_graphics(**graphics_request)

    assert result.scene == scene
    assert result.movie == work / "render.mov"
    assert result.transparent
    assert result.duration_frames == 120
    assert result.fps == Fraction(24)

    render.assert_called_once()
    probe.assert_called_once()
    assemble.assert_called_once()


@patch("clipflow.picture.blender.blender_render.render_blender")
def test_complete_render_requires_trust(render, graphics_request):
    graphics_request["trusted"] = False

    with pytest.raises(PermissionError):
        render_blender_graphics(**graphics_request)

    render.assert_not_called()


@patch("clipflow.picture.blender.blender_render.render_blender")
def test_missing_rendered_scene(render, graphics_request, tmp_path):
    render.return_value = tmp_path

    with pytest.raises(RuntimeError, match="Blender scene"):
        render_blender_graphics(**graphics_request)


@pytest.mark.parametrize(
    "options",
    [
        {"preview_frames": (1, 52, 120)},
        {"scale_percent": 50},
    ],
)
def test_final_rejects_preview_options(options):
    with pytest.raises(ValueError):
        blender_render_command(
            Path("blender.exe"),
            Path("scene.py"),
            Path("parameters.json"),
            Path("output"),
            mode="final",
            **options,
        )


@patch("clipflow.picture.blender.blender_render.subprocess.run")
def test_render_forwards_preview_options(run, blender_scene):
    run.return_value.returncode = 0

    render_blender(
        **blender_scene,
        trusted=True,
        mode="preview",
        preview_frames=(1, 52, 120),
        scale_percent=50,
    )

    command = run.call_args.args[0]

    assert command[-4:] == [
        "--frames", "1,52,120",
        "--scale-percent", "50",
    ]


@pytest.fixture
def preview_request(blender_scene):
    return {
        **blender_scene,
        "width": 1920,
        "height": 1080,
        "duration_frames": 120,
        "frames": (1, 52, 120),
        "scale_percent": 50,
        "trusted": True,
    }


@patch("clipflow.picture.blender.blender_render.render_blender")
def test_preview_preserves_order(render, preview_request, tmp_path):
    directory = tmp_path / "frames"
    directory.mkdir()

    for index in (120, 1, 52):
        Image.new("RGB", (960, 540)).save(
            directory / f"frame_{index:06d}.png"
        )

    render.return_value = tmp_path
    preview_request["frames"] = (120, 1, 52)

    result = preview_blender_graphics(**preview_request)

    assert result.frames == (120, 1, 52)
    assert result.images[0].name == "frame_000120.png"


@patch("clipflow.picture.blender.blender_render.render_blender")
def test_preview_requires_trust(render, preview_request):
    preview_request["trusted"] = False

    with pytest.raises(PermissionError):
        preview_blender_graphics(**preview_request)

    render.assert_not_called()


@patch("clipflow.picture.blender.blender_render.subprocess.run")
@pytest.mark.parametrize("message,devices", [
    (b"Error: System is out of memory", ["card", "processor"]),
    (b"Error: invalid property", ["card"]),
])
def test_only_a_card_failure_renders_again_on_the_processor(run, blender_scene, message, devices, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_BLENDER_DEVICE", "auto")
    used = []

    def render(command, **kwargs):
        card = any(str(part).endswith("device_runtime.py") for part in command)
        used.append("card" if card else "processor")
        kwargs["stdout"].write(message)
        return subprocess.CompletedProcess(command, int(card))

    run.side_effect = render
    if len(devices) == 1:
        with pytest.raises(RuntimeError, match="invalid property"):
            render_blender(**blender_scene, trusted=True)
    else:
        work = render_blender(**blender_scene, trusted=True)
        assert list(blender_scene["output_root"].iterdir()) == [work]
    assert used == devices


def test_stopped_render_keeps_all_but_the_newest_frame(tmp_path):
    work = tmp_path / "work"
    for name, stamp in (("kept/frame_000009.png", 1), ("frames/frame_000001.png", 3), ("frames/frame_000002.png", 2)):
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        os.utime(path, (stamp, stamp))
    assert collect_finished_frames(work, tmp_path / "saved") == 2
    assert {path.name for path in (tmp_path / "saved").iterdir()} == {"frame_000002.png", "frame_000009.png"}
    assert collect_finished_frames(tmp_path / "missing", tmp_path / "none") == 0
    assert not (tmp_path / "none").exists()


@pytest.mark.parametrize("system, place", [
    ("darwin", "Applications/Blender.app/Contents/MacOS/Blender"),
    ("linux", ".local/share/Steam/steamapps/common/Blender/blender"),
])
def test_installed_blender_is_found_on_every_system(tmp_path, monkeypatch, system, place):
    from clipflow.picture.blender import executable

    monkeypatch.delenv("CLIPFLOW_BLENDER_EXE", raising=False)
    monkeypatch.setattr(executable.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(executable.sys, "platform", system)
    monkeypatch.setattr(executable.shutil, "which", lambda name: None)
    program = tmp_path / place
    program.parent.mkdir(parents=True)
    program.touch()
    program.chmod(0o755)
    assert executable.blender_path() == program.resolve()
