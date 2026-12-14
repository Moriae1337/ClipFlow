"""Check graphics command arguments without launching external programs."""

import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from clipflow.rendering import hyperframes
from clipflow.rendering.hyperframes import assemble_graphics_command, hyperframes_command, render_hyperframes

NODE = Path("Node Tools/node.exe")
CLI = Path("HyperFrames CLI/hyperframes.mjs")
PARAMETERS = Path("Scene One/title settings.json")
FRAMES = Path("Scene One/PNG frames")
MOV = Path("Scene One/impact title.mov")


def test_default_render_preserves_paths_and_fractional_rate():
    fps = Fraction(30000, 1001)
    render = hyperframes_command(NODE, CLI, PARAMETERS, FRAMES, fps)
    assert render[:3] == [str(NODE), str(CLI), "render"]
    assert render[render.index("--format") + 1] == "png-sequence"
    assert render[render.index("--fps") + 1] == "30000/1001"
    assert render[render.index("--workers") + 1] == "2"
    assert render[render.index("--variables-file") + 1] == str(PARAMETERS)
    assert render[render.index("--output") + 1] == str(FRAMES)
    assert "--no-browser-gpu" in render and "--quiet" in render

    assemble = assemble_graphics_command(FRAMES, MOV, fps)
    assert assemble[0] == "ffmpeg" and assemble[-1] == str(MOV)
    assert {"-n", "-nostdin", "-an"} <= set(assemble)
    assert assemble[assemble.index("-framerate") + 1] == "30000/1001"
    assert assemble[assemble.index("-start_number") + 1] == "1"
    assert assemble[assemble.index("-i") + 1] == str(FRAMES / "frame_%06d.png")
    assert assemble[assemble.index("-c:v") + 1] == "qtrle"
    assert assemble[assemble.index("-pix_fmt") + 1] == "argb"


def test_direct_mov_uses_requested_workers_and_integer_rate():
    render = hyperframes_command(NODE, CLI, PARAMETERS, MOV, Fraction(30), profile="prores", workers=1)
    assert render[render.index("--format") + 1] == "mov"
    assert render[render.index("--fps") + 1] == "30"
    assert render[render.index("--workers") + 1] == "1"
    assert render[render.index("--output") + 1] == str(MOV)


@pytest.mark.parametrize("fps", [Fraction(0), Fraction(241)])
def test_invalid_frame_rate(fps):
    with pytest.raises(ValueError, match="frame rate"):
        hyperframes_command(NODE, CLI, PARAMETERS, FRAMES, fps)
    with pytest.raises(ValueError, match="frame rate"):
        assemble_graphics_command(FRAMES, MOV, fps)


@pytest.mark.parametrize("workers", [0, True, 1.5])
def test_invalid_worker_count(workers):
    with pytest.raises(ValueError, match="worker count"):
        hyperframes_command(NODE, CLI, PARAMETERS, FRAMES, Fraction(30), workers=workers)


def test_unknown_profile():
    with pytest.raises(ValueError, match="profile"):
        hyperframes_command(NODE, CLI, PARAMETERS, MOV, Fraction(30), profile="webm")


def test_render_requires_explicit_trust():
    with pytest.raises(PermissionError, match="trusted"):
        render_hyperframes(
            node=NODE,
            cli=CLI,
            scene=Path("scene"),
            parameters=PARAMETERS,
            output_root=MOV.parent,
            fps=Fraction(30),
        )


@pytest.mark.parametrize("profile", ["lossless", "prores"])
def test_render_stages_use_fresh_directories(tmp_path, monkeypatch, profile):
    scene = tmp_path / "Scene One"
    scene.mkdir()
    for name in ("index.html", "params.json", "node.exe", "cli.mjs"):
        (scene / name).touch()
    calls = []

    def run(stage, command, cwd, env, timeout):
        calls.append(stage)
        assert env["HYPERFRAMES_NO_TELEMETRY"] == "1"
        target = Path(command[-1])
        if stage == "HyperFrames" and profile == "lossless":
            target.mkdir()
            (target / "frame_000001.png").touch()
        else:
            target.write_bytes(b"render")

    monkeypatch.setattr(hyperframes, "_run_render", run)
    args = dict(
        node=scene / "node.exe",
        cli=scene / "cli.mjs",
        scene=scene,
        parameters=scene / "params.json",
        output_root=tmp_path,
        fps=Fraction(30),
        trusted=True,
        profile=profile,
    )
    first = render_hyperframes(**args)
    second = render_hyperframes(**args)
    assert first != second and first.read_bytes() == second.read_bytes() == b"render"
    assert calls == (["HyperFrames", "FFmpeg"] if profile == "lossless" else ["HyperFrames"]) * 2


def test_render_stage_failure_and_timeout(tmp_path):
    with pytest.raises(RuntimeError, match="bad scene"):
        hyperframes._run_render(
            "test", [sys.executable, "-c", "raise SystemExit('bad scene')"], tmp_path, os.environ.copy(), 10
        )
    with pytest.raises(TimeoutError, match="exceeded"):
        hyperframes._run_render(
            "test", [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, os.environ.copy(), 1
        )
