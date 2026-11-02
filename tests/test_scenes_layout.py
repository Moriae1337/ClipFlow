"""Canonical scenes ownership and layout assertions."""

import importlib
import subprocess
import sys
from pathlib import Path


def test_scenes_vlm_layout_and_exports():
    vlm = importlib.import_module("clipflow.scenes.vlm")
    for name in (
        "SceneDescriber",
        "prepare_description_batch",
        "parse_description_batch",
        "prepare_search_verification",
        "parse_search_verification",
        "source_description_recipe",
        "DESCRIPTION_PROMPT",
        "SEARCH_VERIFICATION_PROMPT",
    ):
        assert hasattr(vlm, name), f"Missing {name} in vlm"

    root = Path(__file__).parents[1] / "clipflow" / "scenes"
    assert not (root / "vlm").is_dir(), "Old clipflow/scenes/vlm directory should not exist"
    assert (root / "vlm.py").is_file(), "clipflow/scenes/vlm.py should exist"


def test_scenes_models_and_lazy_exports():
    from clipflow.scenes import (
        SceneCard,
        SceneDescriber,
        SceneDescription,
        parse_search_verification,
        prepare_description_batch,
        prepare_search_verification,
    )

    assert SceneCard is not None
    assert SceneDescription.__module__ == "clipflow.scenes.models"
    assert SceneDescriber.__module__ == "clipflow.scenes.vlm"
    assert prepare_description_batch.__module__ == "clipflow.scenes.vlm"
    assert prepare_search_verification.__module__ == "clipflow.scenes.vlm"
    assert parse_search_verification.__module__ == "clipflow.scenes.vlm"


def test_scenes_import_lightweight():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import clipflow.scenes
assert not any(name in sys.modules for name in ('librosa', 'scenedetect', 'cv2', 'google.genai'))
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
