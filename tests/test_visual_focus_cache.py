"""Retained focus evidence preserves scoring, invalidation and workflow paths."""

import json

import numpy as np
import pytest

from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.infrastructure import cache


def candidate(path, start=0, end=3, peak=1.4, asset="source"):
    return CandidateSegment(asset_id=asset, file_path=str(path), source_start=start,
                            source_end=end, peak_motion_time=peak)


def scoring(monkeypatch):
    calls = []
    def compute(items, *, decode_status=None):
        calls.append([item.model_dump() for item in items])
        if decode_status is not None:
            decode_status.extend([True] * len(items))
        return [(.7312345678901234 + i * .01, i % 2 == 1) for i in range(len(items))]
    monkeypatch.setattr(cache, "compute_visual_focus_features", compute, raising=False)
    return calls


def test_warm_cache_keeps_exact_values_and_ignores_asset_ids(monkeypatch, tmp_path):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"original video")
    calls = scoring(monkeypatch)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    items = [candidate(source), candidate(source, 3, 6, 4)]
    first = store.focus_for(items)
    remapped = [item.model_copy(update={"asset_id": "renamed", "motion_score": .99}) for item in items]
    second = cache.VideoAnalysisCache(store.directory).focus_for(remapped)
    assert first == second == [(.7312345678901234, False), (.7412345678901234, True)]
    assert len(calls) == 1 and store.entry_count() == 1
    entry = next(store.directory.glob("cf-focus-*.json"))
    assert json.loads(entry.read_text()) == {"format": 1, "features": [list(item) for item in first]}


@pytest.mark.parametrize("change", ["source", "bounds", "peak", "settings"])
def test_source_scene_or_settings_changes_invalidate(monkeypatch, tmp_path, change):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"original video")
    calls = scoring(monkeypatch)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    items = [candidate(source)]
    store.focus_for(items)
    if change == "source":
        source.write_bytes(b"modified source")
    elif change == "bounds":
        items = [candidate(source, end=4)]
    elif change == "peak":
        items = [candidate(source, peak=1.7)]
    else:
        from clipflow.scenes import settings
        monkeypatch.setattr(settings, "VERSION", settings.VERSION + 1)
    store.focus_for(items)
    assert len(calls) == 2


@pytest.mark.parametrize("payload", ["broken", '{"format":1,"features":[]}',
    '{"format":1,"features":[[true,false]]}', '{"format":1,"features":[[0.7,"false"]]}',
    '{"format":1,"features":[[NaN,false]]}', '{"format":1,"features":[[1.1,false]]}',
    '{"format":true,"features":[[0.7,false]]}',
    '{"format":1,"features":[[' + '9' * 400 + ',false]]}'])
def test_corrupt_or_invalid_entries_are_misses(monkeypatch, tmp_path, payload):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"source")
    calls = scoring(monkeypatch)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    expected = store.focus_for([candidate(source)])
    next(store.directory.glob("cf-focus-*.json")).write_text(payload)
    assert store.focus_for([candidate(source)]) == expected
    assert len(calls) == 2


def test_group_order_and_lru_ownership(monkeypatch, tmp_path):
    sources = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for source in sources:
        source.write_bytes(source.name.encode())
    calls = scoring(monkeypatch)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    items = [candidate(sources[0]), candidate(sources[1]), candidate(sources[0], 3, 6, 4)]
    expected = [(.7312345678901234, False), (.7312345678901234, False), (.7412345678901234, True)]
    assert store.focus_for(items) == store.focus_for(items) == expected
    assert len(calls) == 2 and store.entry_count() == 2 and store.size_bytes() > 0
    durable = store.directory / "keep.txt"
    durable.write_text("keep")
    assert store.clear() == 2 and durable.exists()


def test_incomplete_decode_is_returned_but_not_cached(monkeypatch, tmp_path):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"source")
    calls = []
    def compute(items, *, decode_status):
        calls.append(1)
        decode_status.append(len(calls) > 1)
        return [(.5, False)] if len(calls) == 1 else [(.73, False)]
    monkeypatch.setattr(cache, "compute_visual_focus_features", compute, raising=False)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    assert store.focus_for([candidate(source)]) == [(.5, False)]
    assert store.entry_count() == 0
    assert store.focus_for([candidate(source)]) == [(.73, False)]
    assert store.focus_for([candidate(source)]) == [(.73, False)]
    assert len(calls) == 2


def test_write_failure_is_nonfatal(monkeypatch, tmp_path):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"source")
    scoring(monkeypatch)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    def fail(*args):
        raise OSError("read-only cache")
    monkeypatch.setattr(store, "_write_atomic", fail)
    assert store.focus_for([candidate(source)]) == [(.7312345678901234, False)]




@pytest.mark.parametrize("missing,seek_ok", [(0, True), (1, True), (3, True), (0, False)])
def test_real_scoring_keeps_values_and_reports_partial_decoding(monkeypatch, tmp_path, missing, seek_ok):
    from clipflow.scenes.adapters import features
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    opened = []
    frame = np.random.default_rng(7).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    class Capture:
        def __init__(self, path):
            self.reads, self.releases = 0, 0
            opened.append(self)
        def get(self, key):
            return 30
        def set(self, *args):
            return seek_ok
        def read(self):
            self.reads += 1
            return (False, None) if self.reads <= missing else (True, frame)
        def release(self):
            self.releases += 1
    monkeypatch.setattr(features.cv2, "VideoCapture", Capture)
    items = [candidate(source)]
    expected = features.compute_visual_focus_features(items)
    statuses = []
    assert features.compute_visual_focus_features(items, decode_status=statuses) == expected
    assert statuses == [missing == 0 and seek_ok]
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    assert store.focus_for(items) == expected
    assert store.focus_for(items) == expected
    assert len(opened) == (3 if missing == 0 and seek_ok else 4)
    assert store.entry_count() == (1 if missing == 0 and seek_ok else 0)
    assert all(capture.releases == 1 for capture in opened)


def test_source_stat_failure_preserves_uncached_result(monkeypatch, tmp_path):
    calls = scoring(monkeypatch)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    assert store.focus_for([candidate(tmp_path / "missing.mp4")]) == [(.7312345678901234, False)]
    assert len(calls) == 1 and store.entry_count() == 0


def test_healthy_neutral_score_can_be_cached(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    calls = []
    def compute(items, *, decode_status):
        calls.append(1)
        decode_status.append(True)
        return [(.5, False)]
    monkeypatch.setattr(cache, "compute_visual_focus_features", compute)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    assert store.focus_for([candidate(source)]) == store.focus_for([candidate(source)]) == [(.5, False)]
    assert calls == [1] and store.entry_count() == 1


def test_focus_entries_participate_in_shared_budget(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    scoring(monkeypatch)
    store = cache.VideoAnalysisCache(tmp_path / "cache", max_bytes=1)
    assert store.focus_for([candidate(source)]) == [(.7312345678901234, False)]
    assert store.entry_count() == 0 and store.size_bytes() == 0


def test_one_incomplete_scene_prevents_retaining_the_source_group(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    calls = []
    def compute(items, *, decode_status):
        calls.append(1)
        decode_status.extend([True, False] if len(calls) == 1 else [True, True])
        return [(.7, False), (.8, True)]
    monkeypatch.setattr(cache, "compute_visual_focus_features", compute)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    scenes = [candidate(source), candidate(source, 3, 6, 4)]
    assert store.focus_for(scenes) == [(.7, False), (.8, True)]
    assert store.entry_count() == 0
    store.focus_for(scenes)
    store.focus_for(scenes)
    assert len(calls) == 2 and store.entry_count() == 1


@pytest.mark.parametrize("error", [RuntimeError("scoring failed"), KeyboardInterrupt("cancelled")])
def test_scoring_error_or_interruption_is_not_cached(monkeypatch, tmp_path, error):
    from clipflow.scenes.adapters import features
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(features, "compute_auto_ai_scores", fail)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt, match="cancelled"):
            store.focus_for([candidate(source)])
    else:
        assert store.focus_for([candidate(source)]) == [(.5, False)]
    assert store.entry_count() == 0
