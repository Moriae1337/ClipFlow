"""Exercise the SAM boundary without weights or optional inference packages."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from clipflow.segmentation.sam2_backend import SamSegmenter


def test_configuration_errors_before_inference(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="Unknown SAM model"):
        SamSegmenter("unknown")
    with pytest.raises(FileNotFoundError, match="tiny.pt"):
        SamSegmenter()
    (tmp_path / "tiny.pt").touch()
    with pytest.raises(RuntimeError, match="dependencies"):
        SamSegmenter()


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(tmp_path))
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    build = Mock()
    predict = Mock()
    monkeypatch.setitem(sys.modules, "sam2.build_sam", SimpleNamespace(build_sam2=build))
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", SimpleNamespace(SAM2ImagePredictor=predict))
    (tmp_path / "tiny.pt").touch()
    return SamSegmenter(), build, predict.return_value


def test_two_frames_share_one_model(backend):
    segmenter, build, predictor = backend
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    frame[0, 0] = [10, 20, 30]
    box = (1, 0, 3, 2)
    foreground = np.array([[[False, True, True], [False, True, False]]])
    predictor.predict.return_value = foreground, None, None
    mask = segmenter.segment(frame, box)
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask, [[0, 255, 255], [0, 255, 0]])
    np.testing.assert_array_equal(predictor.set_image.call_args.args[0][0, 0], [30, 20, 10])
    np.testing.assert_array_equal(predictor.predict.call_args.kwargs["box"], box)
    assert predictor.predict.call_args.kwargs["multimask_output"] is False
    segmenter.segment(np.zeros_like(frame), box)
    assert predictor.set_image.call_count == 2
    build.assert_called_once()
    assert segmenter.device == "cpu"


def test_invalid_inputs_do_not_reach_predictor(backend):
    segmenter, _, predictor = backend
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    for invalid in (frame[:, :, 0], frame.astype(np.float32)):
        with pytest.raises(ValueError, match="uint8 BGR"):
            segmenter.segment(invalid, (0, 0, 3, 2))
    for box in ((0, 0, 3, 3), (1, 0, 1, 2), (-1, 0, 3, 2)):
        with pytest.raises(ValueError, match="Invalid segmentation box"):
            segmenter.segment(frame, box)
    predictor.set_image.assert_not_called()
