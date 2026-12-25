"""Exercise the SAM boundary without weights or optional inference packages."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from clipflow.picture.segmentation.sam2_backend import SamSegmenter


def test_configuration_errors_before_inference(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(tmp_path))
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPFLOW_MODELS_DIR", str(tmp_path / "shared"))
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="Unknown SAM model"):
        SamSegmenter("unknown")
    with pytest.raises(FileNotFoundError, match="tiny.pt"):
        SamSegmenter()
    (tmp_path / "tiny.pt").touch()
    with pytest.raises(RuntimeError, match="dependencies"):
        SamSegmenter()
    monkeypatch.delenv("CLIPFLOW_SAM_DIR")
    with pytest.raises(FileNotFoundError) as error:
        SamSegmenter()
    assert str(tmp_path / "shared" / "segmentation" / "tiny.pt") in str(error.value)
    monkeypatch.delenv("CLIPFLOW_MODELS_DIR")
    with pytest.raises(FileNotFoundError) as error:
        SamSegmenter()
    assert str(tmp_path / "data" / "models" / "segmentation" / "tiny.pt") in str(error.value)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", "relative")
    with pytest.raises(ValueError, match="CLIPFLOW_DATA_DIR"):
        SamSegmenter()


@pytest.fixture
def backend(tmp_path, monkeypatch, request):
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(tmp_path))
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    build = Mock()
    predict = Mock()
    monkeypatch.setitem(sys.modules, "sam2.build_sam", SimpleNamespace(build_sam2=build))
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", SimpleNamespace(SAM2ImagePredictor=predict))
    (tmp_path / "tiny.pt").touch()
    (tmp_path / "base_plus.pt").touch()
    model = getattr(request, "param", None)
    return SamSegmenter(model) if model else SamSegmenter(), build, predict.return_value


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


@pytest.mark.parametrize(
    ("backend", "model", "resolution"),
    [("fast", "tiny", 512), ("base_plus", "base_plus", 1024)],
    indirect=["backend"],
)
def test_model_grid(backend, model, resolution, tmp_path):
    segmenter, build, predictor = backend
    assert (segmenter.model_name, segmenter.resolution) == (model, resolution)
    assert build.call_args.args[1] == str(tmp_path / f"{model}.pt")
    overrides = build.call_args.kwargs["hydra_overrides_extra"]
    if resolution == 512:
        assert "++model.image_size=512" in overrides
        assert predictor._bb_feat_sizes == [(128, 128), (64, 64), (32, 32)]
    else:
        assert not overrides


def test_invalid_points_and_failed_frame_change(backend):
    segmenter, _, predictor = backend
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    box = (0, 0, 3, 2)
    with pytest.raises(RuntimeError, match="Segment a frame"):
        segmenter.refine()
    predictor.predict.return_value = np.zeros((1, 2, 3), dtype=bool), None, None
    segmenter.segment(frame, box)
    with pytest.raises(ValueError, match="Point outside frame"):
        segmenter.refine(negative=((3, 0),))
    with pytest.raises(ValueError, match="Point outside frame"):
        segmenter.segment(frame, box, positive=((1, 2),))
    predictor.set_image.assert_called_once()
    predictor.predict.assert_called_once()
    with pytest.raises(RuntimeError, match="Segment a frame"):
        segmenter.refine()
