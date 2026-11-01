"""Rendering owners preserve frame results and public calls without importing native execution."""

import importlib
import inspect
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from clipflow.contracts.plan import EditPlan


def contract():
    return json.loads(
        (Path(__file__).parent / "fixtures/rendering_refactor_contract.json").read_text(encoding="utf-8")
    )


def test_rendering_has_separate_canonical_timeline_command_and_execution_owners():
    timeline = importlib.import_module("clipflow.rendering.timeline")
    commands = importlib.import_module("clipflow.rendering.commands")
    renderer = importlib.import_module("clipflow.rendering.renderer")
    assert timeline._VideoPart.__module__ == timeline.__name__
    assert timeline._timeline_video_parts.__module__ == timeline.__name__
    assert commands.build_preview_command.__module__ == commands.__name__
    assert renderer.render_preview.__module__ == renderer.__name__
    assert renderer.build_preview_command is commands.build_preview_command


def test_rendering_frame_results_match_the_original_owner():
    from clipflow.rendering.timeline import _timeline_video_parts

    for case in contract()["timeline_cases"]:
        parts, frames = _timeline_video_parts(EditPlan.model_validate(case["plan"]), case["fps"])
        assert [asdict(part) for part in parts] == case["parts"], case["name"]
        assert frames == case["frames"], case["name"]


def test_rendering_public_signatures_are_unchanged():
    from clipflow.rendering.commands import build_preview_command
    from clipflow.rendering.renderer import render_preview

    actual = {fn.__name__: str(inspect.signature(fn)) for fn in (build_preview_command, render_preview)}
    assert actual == contract()["signatures"]


def test_pure_rendering_modules_do_not_import_execution_or_media_backends():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from clipflow.rendering.timeline import _timeline_video_parts
from clipflow.rendering.commands import build_preview_command
assert 'clipflow.rendering.renderer' not in sys.modules
assert not any(name in sys.modules for name in ('cv2', 'librosa', 'soundfile', 'torch'))
""",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
