"""Canonical scenes ownership and layout assertions."""

import importlib
import subprocess
import sys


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


def test_scenes_models_and_lazy_exports():
    from clipflow.scenes import (
        SceneCard,
        SceneDescriber,
        SceneDescription,
        parse_search_verification,
        prepare_description_batch,
        prepare_search_verification,
    )

    assert all(callable(item) for item in (
        SceneCard, SceneDescription, SceneDescriber, parse_search_verification,
        prepare_description_batch, prepare_search_verification,
    ))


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
