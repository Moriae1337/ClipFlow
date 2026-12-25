"""Import and ownership contracts without external inference or media decoding."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", [
    "clipflow.source.dialogue.whisper",
])
def test_audio_adapters_import_without_video_dependencies(module):
    code = f"""
import importlib, importlib.abc, sys
class BlockVideo(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'cv2', 'scenedetect', 'librosa'}}:
            raise AssertionError('Video dependency: ' + fullname)
sys.meta_path.insert(0, BlockVideo())
importlib.import_module({module!r})
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_plan_discards_retired_effects_when_loading_existing_artifacts():
    from clipflow.core.contracts.plan import EditPlan

    plan = EditPlan.model_validate(dict(
        music_path="music.wav", music_end=2,
        sfx_overlays=[dict(asset_path="missing-effect.wav", source_start=0, source_end=1,
                           timeline_start=0, event_id="old", description="hit",
                           original_source="video.mp4", original_start=0, original_end=1)],
    ))
    assert set(plan.model_dump()) == {
        "music_path", "music_start", "music_end", "clips", "dialogue_overlays",
    }
