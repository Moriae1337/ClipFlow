"""Check mask delivery on small prepared sources."""

import subprocess
from fractions import Fraction

import numpy as np
import pytest

from clipflow.core.workspace import Workspace
from clipflow.picture.segmentation.mask_registry import MaskRegistryStore
from clipflow.picture.segmentation.storage import MaskRevision


@pytest.fixture
def workspace(tmp_path):
    for name, color, count in [("base", "blue", 8), ("top", "red", 4)]:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={color}:s=64x36:r=30000/1001",
                "-frames:v",
                str(count),
                str(tmp_path / f"{name}.mp4"),
            ],
            check=True,
        )
    return Workspace(tmp_path)


def test_mask_correction_keeps_prefix_and_pinned_version(workspace, monkeypatch):
    from clipflow.picture.segmentation.layer_masks import correct
    from clipflow.picture.segmentation.sam2_backend import SamSegmenter, SamVideoTracker

    store = MaskRegistryStore(workspace.root)
    first = store.storage.save(
        MaskRevision((np.full((36, 64), 255, np.uint8),) * 3),
        source_id="top.mp4",
        start_frame=1,
        fps=Fraction(30000, 1001),
    )
    store.register("m", first, "manual", {})

    def predict(self, frame, box, *, positive, negative):
        assert positive == ((2, 3),) and negative == ((7, 9),)
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[:5] = 255
        return mask

    from clipflow.picture.segmentation import layer_masks

    monkeypatch.setattr(layer_masks, "_predictors", layer_masks._Predictors())
    monkeypatch.setattr(layer_masks, "_model_key", lambda model: model)
    resets = []
    monkeypatch.setattr(SamSegmenter, "reset", lambda *_: resets.append(True))
    monkeypatch.setattr(SamSegmenter, "__init__", lambda *_: None)
    monkeypatch.setattr(SamSegmenter, "segment", predict)
    monkeypatch.setattr(SamVideoTracker, "__init__", lambda *_: None)
    monkeypatch.setattr(SamVideoTracker, "track", lambda self, path, seed, **kw: enumerate([seed, seed]))
    correct(workspace, "m", 2, (0, 0, 12, 12), [(2, 3)], [(7, 9)], "fast", 1)
    assert resets == [True]
    changed = store.storage.load(store.resolve("m")).masks
    assert [int(m[-1, 0]) for m in changed] == [255, 0, 0]
    assert store.resolve("m", 1) == first
    assert store.resolve("m", 2) != first


def test_compare_masks_on_absolute_grid(workspace):
    from clipflow.picture.segmentation.layer_masks import inspect_sequence

    store = MaskRegistryStore(workspace.root)
    original = np.zeros((36, 64), np.uint8)
    original[:, :24] = 255
    changed = original.copy()
    changed[:, :8] = 200
    changed[:, 28:30] = 127
    changed[4:6, 12:14] = 0
    for start, seq in [(1, (original,) * 3), (1, (original, changed, original)), (0, (original,))]:
        entry = store.storage.save(
            MaskRevision(seq), source_id="base.mp4", start_frame=start, fps=Fraction(30000, 1001)
        )
        store.register("subject", entry, "manual", {})
    info, data = inspect_sequence(workspace, "subject", 2, 1, frames=[3, 2], video="base.mp4")
    with pytest.raises(ValueError, match="different video"):
        inspect_sequence(workspace, "subject", 2, frames=[3], video="top.mp4")
    assert data.startswith(bytes.fromhex("ffd8"))
    assert [x["frame"] for x in info["frames"]] == [2, 3]
    assert info["frames"][0]["lost_px"] == 292
    assert info["frames"][0]["enclosed_gaps"] == {"count": 1, "min_px": 4, "max_px": 4}
    assert info["frames"][0]["added_px"] == 72
    assert info["frames"][1]["lost_px"] == 0
    with pytest.raises(ValueError):
        inspect_sequence(workspace, "subject", 3, 1)
    with pytest.raises(ValueError):
        inspect_sequence(workspace, "subject", 1, frames=[0])
    assert store.resolve("subject") == entry


def test_auto_review_spots_transient_mask_changes():
    from clipflow.picture.segmentation.layer_masks import select_frames

    m = np.zeros((90, 160), np.uint8)
    m[10:80, 20:110] = 255
    seq = [m] * 16
    seq[3] = np.zeros_like(m)
    seq[11] = m.copy()
    seq[11][3:6, 122:125] = 255
    assert select_frames(iter(seq), 5) == [0, 3, 8, 11, 15]
    assert select_frames([m], 5) == [0]
    assert select_frames([m] * 4, 1, comparison=[m, m, m, seq[3]]) == [3]


def test_predictor_reuse_is_bounded_and_failure_discards_state(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from clipflow.picture.segmentation import layer_masks as lm
    from clipflow.picture.segmentation import sam2_backend as backend

    weights = tmp_path / "tiny.pt"
    weights.write_bytes(b"A")
    monkeypatch.delenv("CLIPFLOW_SAM_CACHE", raising=False)
    monkeypatch.setattr(lm, "_predictors", lm._Predictors())
    monkeypatch.setattr(backend, "resolve_model", lambda model: ("config", weights, "cpu", []))
    construct = Mock(side_effect=lambda model: object())
    monkeypatch.setattr(backend, "SamSegmenter", construct)
    for preset in ("fast", "fast", "balanced"):
        with lm._session(preset) as pair:
            assert pair.video is None
    assert construct.call_count == 2
    weights.write_bytes(b"BB")
    with pytest.raises(RuntimeError):
        with lm._session("balanced"):
            raise RuntimeError("Failed inference")
    assert construct.call_count == 3 and lm._predictors.image is None
    monkeypatch.setenv("CLIPFLOW_SAM_CACHE", "0")
    with lm._session("fast"):
        pass
    assert lm._predictors.image is None


def test_only_masks_accept_other_color_tags(tmp_path):
    from clipflow.core import processes
    from clipflow.picture.rendering.stream_info import preview_stream

    video = tmp_path / "old.mp4"
    processes.run_checked(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x36:d=0.2", "-pix_fmt", "yuv420p",
                           "-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m", str(video)])
    with pytest.raises(ValueError, match="BT.709"):
        preview_stream(video)
    assert preview_stream(video, any_color=True)["color_space"] == "smpte170m"
