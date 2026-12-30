"""Check graphics command arguments without launching external programs."""

import os
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from clipflow.picture.graphics import hyperframes
from clipflow.picture.graphics.graphics_video import assemble_graphics_command
from clipflow.picture.graphics.hyperframes import hyperframes_command, render_hyperframes

NODE = Path("Node Tools/node.exe")
CLI = Path("HyperFrames CLI/hyperframes.mjs")
PARAMETERS = Path("Scene One/title settings.json")
FRAMES = Path("Scene One/PNG frames")
MOV = Path("Scene One/impact title.mov")


@pytest.mark.parametrize("fps", [Fraction(0)])
def test_invalid_frame_rate(fps):
    with pytest.raises(ValueError, match="frame rate"):
        hyperframes_command(NODE, CLI, PARAMETERS, FRAMES, fps)
    with pytest.raises(ValueError, match="frame rate"):
        assemble_graphics_command(FRAMES, MOV, fps)


def test_opaque_frames_use_the_smaller_lossless_codec():
    assert "qtrle" in assemble_graphics_command(FRAMES, MOV, Fraction(30))
    command = assemble_graphics_command(FRAMES, MOV, Fraction(30), pixels="bgr0")
    assert "ffv1" in command and command[command.index("-pix_fmt") + 1] == "bgr0"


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

    def run(stage, command, cwd, env):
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


def test_render_stage_failure_and_timeout(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="bad scene"):
        hyperframes._run_render(
            "test", [sys.executable, "-c", "raise SystemExit('bad scene')"], tmp_path, os.environ.copy()
        )
    monkeypatch.setattr(hyperframes, "STAGE_TIMEOUT", 1)
    with pytest.raises(TimeoutError, match="exceeded"):
        hyperframes._run_render(
            "test", [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, os.environ.copy()
        )
