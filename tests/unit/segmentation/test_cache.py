"""Check SAM lookup and invalidation without optional inference dependencies."""

from dataclasses import replace
from fractions import Fraction
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from clipflow.segmentation import cache


@pytest.fixture
def shot(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(tmp_path))
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "index"))
    (tmp_path / "tiny.pt").write_bytes(b"old")
    frames = tmp_path / "shot"
    frames.mkdir()
    for i in (10, 2):
        assert cv2.imwrite(str(frames / f"{i}.jpg"), np.full((2, 3, 3), i, np.uint8))
    request = cache.SegmentationRequest("source", 514, Fraction(30000, 1001), 1, (0, 0, 3, 2))
    image, video = Mock(), Mock()
    monkeypatch.setattr(cache, "SamSegmenter", image)
    monkeypatch.setattr(cache, "SamVideoTracker", video)
    image.return_value.segment.return_value = np.ones((2, 3), np.uint8)
    video.return_value.track.side_effect = lambda path, seed, **kw: enumerate((seed, seed))
    return frames, request, image, video


def test_persistent_lookup_and_project_isolation(shot, tmp_path):
    frames, req, image, video = shot
    store = cache.MaskCache(tmp_path)
    track, hit = store.get_or_create(frames, req)
    assert not hit and track.start_frame == 514
    assert image.return_value.segment.call_args.args[0][0, 0, 0] == 10
    assert video.return_value.track.call_args.kwargs["start_frame"] == 1
    assert cache.MaskCache(tmp_path).get_or_create(frames, req) == (track, True)
    image.assert_called_once_with("balanced")
    video.assert_called_once_with("fast")
    assert not cache.MaskCache(tmp_path / "other").get_or_create(frames, req)[1]
    archive = tmp_path / track.asset_path
    archive.unlink()
    assert store.get_or_create(frames, req) == (track, False)
    archive.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="archive"):
        store.get_or_create(frames, req)


def test_input_changes_and_return_to_saved_version(shot, tmp_path):
    frames, req, image, _ = shot
    store = cache.MaskCache(tmp_path)
    original, _ = store.get_or_create(frames, req)
    for change in (
        dict(positive=((1, 1),)),
        dict(negative=((1, 1),)),
        dict(box=(1, 0, 3, 2)),
        dict(seed_frame=0),
        dict(image_model="fast"),
        dict(video_model="balanced"),
        dict(fps=Fraction(30)),
        dict(start_frame=0),
        dict(source_id="new"),
    ):
        assert not store.get_or_create(frames, replace(req, **change))[1]
    (tmp_path / "tiny.pt").write_bytes(b"new")
    assert not store.get_or_create(frames, req)[1]
    (tmp_path / "tiny.pt").write_bytes(b"old")
    earlier = frames / "2.jpg"
    saved = earlier.read_bytes()
    earlier.write_bytes((frames / "10.jpg").read_bytes())
    assert not store.get_or_create(frames, req)[1]
    earlier.write_bytes(saved)
    assert store.get_or_create(frames, req) == (original, True)
    image.return_value.segment.return_value = np.zeros((2, 3), np.uint8)
    changed, _ = store.get_or_create(frames, replace(req, positive=((2, 0),)))
    assert changed.id != original.id
    assert store.get_or_create(frames, req) == (original, True)


def test_changed_inputs_during_tracking_do_not_publish(shot, tmp_path):
    frames, req, _, video = shot
    store = cache.MaskCache(tmp_path)

    def track(path, seed, **kwargs):
        yield 0, seed
        (tmp_path / "tiny.pt").write_bytes(b"changed")
        yield 1, seed

    video.return_value.track.side_effect = track
    with pytest.raises(RuntimeError, match="changed"):
        store.get_or_create(frames, req)
    assert not store.index.exists()
