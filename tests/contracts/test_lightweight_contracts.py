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


def test_edit_plan_round_trips_defaults_and_rejects_retired_fields():
    from clipflow.core.contracts.plan import EditPlan

    clip = dict(asset_path="video.mp4", source_start=0, source_end=2, timeline_start=0, timeline_end=2)
    plan = EditPlan(music_path="music.wav", music_end=2, clips=[clip])
    data = plan.model_dump(mode="json")
    assert data["transitions"] == [] and data["transition_fps"] is None
    assert data["clips"][0]["effect_stack"] is None and data["clips"][0]["time_map"] is None
    assert EditPlan.model_validate(data) == plan
    with pytest.raises(ValueError, match="sfx_overlays"):
        EditPlan.model_validate(dict(data, sfx_overlays=[]))
