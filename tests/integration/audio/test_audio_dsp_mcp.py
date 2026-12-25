"""Exercise the production stdio entry point with nonmusical PCM fixtures."""


import numpy as np
import pytest
import soundfile as sf

from clipflow.core.contracts.sound.audio_effects import AudioDSP
from clipflow.core.workspace import Workspace
from clipflow.sound.dsp_library import apply_audio_dsp, inspect_audio_dsp, save_audio_dsp

RECIPE = {
    "format": "clipflow.audio-dsp/1",
    "nodes": [
        {"op": "abs", "source": 0},
        {"op": "mean", "source": 1, "frames": 32},
        {"op": "multiply", "source": 0, "other": 2},
    ],
}


def test_workspace_and_file_limits(tmp_path):
    ws = Workspace(tmp_path)
    recipe = AudioDSP.model_validate(RECIPE)
    saved = save_audio_dsp(ws, recipe)
    assert save_audio_dsp(ws, recipe) == saved
    path = tmp_path / saved["path"]
    path.write_bytes(bytes(8193))
    with pytest.raises(ValueError, match="8 KiB"):
        inspect_audio_dsp(ws, saved["recipe_id"])
    with pytest.raises(ValueError):
        inspect_audio_dsp(ws, "../outside")
    source = tmp_path / "sound.wav"
    for raw in (bytes(1048577), b"invalid"):
        source.write_bytes(raw)
        with pytest.raises(ValueError):
            apply_audio_dsp(ws, source.name, recipe, None, False)
    sf.write(source, np.zeros(400), 8000, subtype="PCM_24")
    with pytest.raises(ValueError, match="PCM16"):
        apply_audio_dsp(ws, source.name, recipe, None, False)
    with pytest.raises(ValueError, match="workspace"):
        apply_audio_dsp(ws, "../outside.wav", recipe, None, False)
    assert not (tmp_path / "output").exists()
