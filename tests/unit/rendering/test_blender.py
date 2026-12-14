"""Check Blender command construction and version detection."""

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from clipflow.rendering.blender import (
    blender_command,
    blender_render_command,
    preview_blender_graphics,
    probe_blender,
    probe_blender_scene,
    render_blender,
    render_blender_graphics,
    validate_blender_frames,
    validate_blender_scene,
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


@pytest.fixture
def rendered_frames(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()

    for index in range(1, 4):
        image = Image.new("RGBA", (64, 36), (255, 200, 0, 128))
        image.save(frames / f"frame_{index:06d}.png")

    return tmp_path


def test_valid_blender_frames(rendered_frames):
    result = validate_blender_frames(
        rendered_frames,
        width=64,
        height=36,
        duration_frames=3,
        require_transparency=True,
    )

    assert result["frame_count"] == 3
    assert result["transparent"] is True
    assert result["visible"] is True


def test_missing_blender_frame(rendered_frames):
    (rendered_frames / "frames/frame_000002.png").unlink()

    with pytest.raises(ValueError, match="Missing frame"):
        validate_blender_frames(
            rendered_frames, width=64, height=36, duration_frames=3,
        )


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
        tmp_path, width=64, height=36, duration_frames=120, frame=52,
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


def test_valid_blender_scene(scene_metadata):
    result = validate_blender_scene(
        scene_metadata,
        width=1920,
        height=1080,
        fps=Fraction(24),
        duration_frames=120,
    )

    assert result["camera"] == "Camera"
    assert result["duration_frames"] == 120


@pytest.mark.parametrize(
    "change",
    [
        {"camera": None},
        {"camera_type": "MESH"},
        {"width": 1280},
        {"height": 720},
        {"fps": 30},
        {"fps_base": 0},
        {"frame_start": 0},
        {"frame_end": 119},
        {"frame_step": 2},
    ],
)
def test_invalid_blender_scene(scene_metadata, change):
    with pytest.raises(ValueError):
        validate_blender_scene(
            {**scene_metadata, **change},
            width=1920,
            height=1080,
            fps=Fraction(24),
            duration_frames=120,
        )


def test_blender_fractional_fps(scene_metadata):
    scene_metadata.update(
        fps=30,
        fps_base=1.0010000467300415,
    )

    result = validate_blender_scene(
        scene_metadata,
        width=1920,
        height=1080,
        fps=Fraction(30000, 1001),
        duration_frames=120,
    )

    assert result["fps"] == "30000/1001"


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


@patch("clipflow.rendering.blender.subprocess.run")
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


@patch("clipflow.rendering.blender._assemble_blender_video")
@patch("clipflow.rendering.blender.probe_blender_scene")
@patch("clipflow.rendering.blender.render_blender")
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


@patch("clipflow.rendering.blender.render_blender")
def test_complete_render_requires_trust(render, graphics_request):
    graphics_request["trusted"] = False

    with pytest.raises(PermissionError):
        render_blender_graphics(**graphics_request)

    render.assert_not_called()


@patch("clipflow.rendering.blender.render_blender")
def test_missing_rendered_scene(render, graphics_request, tmp_path):
    render.return_value = tmp_path

    with pytest.raises(RuntimeError, match="Blender scene"):
        render_blender_graphics(**graphics_request)


@patch("clipflow.rendering.blender._assemble_blender_video")
@patch("clipflow.rendering.blender.probe_blender_scene")
@patch("clipflow.rendering.blender.render_blender")
def test_invalid_scene_stops_assembly(
    render, probe, assemble, graphics_request, scene_metadata, tmp_path,
):
    (tmp_path / "scene.blend").write_bytes(b"scene")
    render.return_value = tmp_path
    probe.return_value = {**scene_metadata, "camera": None}

    with pytest.raises(ValueError, match="camera"):
        render_blender_graphics(**graphics_request)

    assemble.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"width": 0},
        {"height": -1},
        {"duration_frames": 0},
        {"fps": Fraction(0)},
        {"fps": Fraction(241)},
        {"assembly_timeout": 0},
    ],
)
@patch("clipflow.rendering.blender.render_blender")
def test_invalid_graphics_request(render, graphics_request, change):
    with pytest.raises(ValueError):
        render_blender_graphics(**{**graphics_request, **change})

    render.assert_not_called()


def test_multiple_blender_preview_frames():
    command = blender_render_command(
        Path("blender.exe"),
        Path("scene.py"),
        Path("parameters.json"),
        Path("output"),
        mode="preview",
        preview_frames=(1, 52, 120),
        scale_percent=50,
    )

    assert command[-4:] == [
        "--frames", "1,52,120",
        "--scale-percent", "50",
    ]


@pytest.mark.parametrize(
    "options",
    [
        {"preview_frames": ()},
        {"preview_frames": (0, 1)},
        {"preview_frames": (1, 1)},
        {"preview_frames": (True, 2)},
        {"preview_frames": tuple(range(1, 18))},
        {"frame": 1, "preview_frames": (2, 3)},
        {"scale_percent": 0},
        {"scale_percent": 101},
        {"scale_percent": True},
        {"scale_percent": 0.5},
    ],
)
def test_invalid_multiple_preview_options(options):
    with pytest.raises(ValueError):
        blender_render_command(
            Path("blender.exe"),
            Path("scene.py"),
            Path("parameters.json"),
            Path("output"),
            mode="preview",
            **options,
        )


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


@patch("clipflow.rendering.blender.subprocess.run")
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


@patch("clipflow.rendering.blender.render_blender")
def test_blender_graphics_preview(render, preview_request, tmp_path):
    directory = tmp_path / "frames"
    directory.mkdir()

    for index in (1, 52, 120):
        image = Image.new("RGB", (960, 540))
        image.save(directory / f"frame_{index:06d}.png")

    render.return_value = tmp_path

    result = preview_blender_graphics(**preview_request)

    assert result.width == 960
    assert result.height == 540
    assert result.frames == (1, 52, 120)
    assert len(result.images) == 3
    assert all(path.is_file() for path in result.images)

    render.assert_called_once()
    assert render.call_args.kwargs["mode"] == "preview"
    assert render.call_args.kwargs["scale_percent"] == 50


@patch("clipflow.rendering.blender.render_blender")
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


@pytest.mark.parametrize(
    "change",
    [
        {"frames": ()},
        {"frames": (121,)},
        {"frames": (1, 1)},
        {"frames": (0,)},
        {"frames": (True,)},
        {"frames": tuple(range(1, 18))},
        {"scale_percent": 0},
        {"scale_percent": 101},
        {"width": 1, "scale_percent": 10},
    ],
)
@patch("clipflow.rendering.blender.render_blender")
def test_invalid_graphics_preview(render, preview_request, change):
    with pytest.raises(ValueError):
        preview_blender_graphics(**{**preview_request, **change})

    render.assert_not_called()


@patch("clipflow.rendering.blender.render_blender")
def test_preview_rejects_missing_frame(
    render, preview_request, tmp_path,
):
    directory = tmp_path / "frames"
    directory.mkdir()

    Image.new("RGB", (960, 540)).save(
        directory / "frame_000001.png"
    )

    render.return_value = tmp_path

    with pytest.raises(ValueError, match="Missing frame"):
        preview_blender_graphics(**preview_request)


@patch("clipflow.rendering.blender.render_blender")
def test_preview_requires_trust(render, preview_request):
    preview_request["trusted"] = False

    with pytest.raises(PermissionError):
        preview_blender_graphics(**preview_request)

    render.assert_not_called()
