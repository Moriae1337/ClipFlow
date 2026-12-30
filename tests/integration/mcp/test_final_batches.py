"""Regression checks for local revisions, review evidence and media processing."""

from unittest.mock import Mock

import numpy as np
import pytest

from clipflow import sdk
from clipflow.core.contracts.sound.speech import AUDIO_SAMPLE_RATE
from clipflow.core.workspace import Workspace
from clipflow.picture.rendering.raster.blend import blend_source
from clipflow.picture.segmentation.sam2_backend import SamSegmenter
from clipflow.sound import sound_timeline


def test_ranked_segmentation_prefers_a_mask_matching_the_points():
    sam = object.__new__(SamSegmenter)
    sam.predictor = Mock()
    full = np.ones((4, 5), dtype=bool)
    target = full.copy()
    target[:, 3:] = False
    sam.predictor.predict.side_effect = [([full], [1], None), ([target], [0.8], None)]
    prompts = dict(positive=((1, 1),), negative=((4, 1),))
    first = sam.segment(np.zeros((4, 5, 3), np.uint8), (0, 0, 3, 4), ranked=True, **prompts)
    np.testing.assert_array_equal(first, target * 255)
    assert sam.predictor.predict.call_count == 2
    sam.predictor.set_image.assert_called_once()


def test_adaptive_voice_prefers_fewer_gaps(tmp_path, monkeypatch):
    band, dem = 2, 15
    (tmp_path / "source.mp4").touch()
    rate = AUDIO_SAMPLE_RATE
    monkeypatch.setattr(sound_timeline, "read_audio", lambda *args: np.full((rate, 2), 0.1, np.float32))

    def infer(ws, name, samples, **kwargs):
        samples[:(band if name == "bandit" else dem) * (rate // 20)] = 0
        return {"speech" if name == "bandit" else "demucs_vocals": samples}

    monkeypatch.setattr(sound_timeline, "_infer", infer)
    result = sound_timeline.separate_audio(Workspace(tmp_path), "source.mp4", 0, 1, "adaptive")
    assert result["selected_model"] == "bandit"
    assert result["weak_blocks_50ms"] == {"speech": band, "demucs_vocals": dem}


def test_sdk_replays_child_diagnostics_to_redirected_stderr_on_error():
    import io
    import os

    stream = io.StringIO()
    with pytest.raises(RuntimeError, match="session failed"), sdk._server_stderr(stream) as log:
        os.write(log.fileno(), b"child diagnostics")
        raise RuntimeError("session failed")
    assert stream.getvalue() == "child diagnostics"
    assert log.closed


def test_sparse_blend_matches_dense_crop():
    base = np.full((130, 12, 4), 0.25, np.float32)
    base[..., 3] = 1
    top = base.copy()
    top[:, :3] = top[:, 9:] = 0
    expected = blend_source(base, base, "screen", 0.8, "bt709")
    expected[:, :3] = expected[:, 9:] = 0
    np.testing.assert_array_equal(blend_source(base, top, "screen", 0.8, "bt709"), expected)
