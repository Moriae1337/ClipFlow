"""Concurrent inspection retains failure order and decoder ownership."""

from threading import Barrier, Event, get_ident

import numpy as np
import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.source.scenes import scene_inspection
from clipflow.source.scenes import span_decoder as inspector


def candidates():
    return [
        CandidateSegment(asset_id="v", file_path="fake", source_start=i, source_end=i + 1) for i in range(3)
    ]


def captures(monkeypatch, barrier=None, failure=None, frame_count=90):
    instances = []

    class Capture:
        def __init__(self, path):
            self.owner = get_ident()
            self.position = 0
            self.first_read = True
            self.releases = 0
            instances.append(self)

        def isOpened(self):
            return True

        def get(self, key):
            assert self.owner == get_ident()
            return 30 if key == inspector.cv2.CAP_PROP_FPS else frame_count

        def set(self, key, position):
            assert self.owner == get_ident()
            self.position = position
            self.decode_first = position

        def read(self):
            assert self.owner == get_ident()
            if self.first_read and barrier is not None:
                self.first_read = False
                barrier.wait(timeout=5)
            if failure is not None and self.decode_first == 24 and self.position >= 30:
                raise failure
            self.position += 1
            return True, np.zeros((24, 32, 3), dtype=np.uint8)

        def release(self):
            assert self.owner == get_ident()
            self.releases += 1

    monkeypatch.setattr(inspector.cv2, "VideoCapture", Capture)
    return instances


@pytest.mark.parametrize("workers", [2])
def test_spans_do_not_depend_on_the_worker_count(monkeypatch, workers):
    instances = captures(monkeypatch)
    found = scene_inspection.inspect_visual_sources([2, 0, 1, 0], candidates(), scene_workers=workers)
    assert list(found) == ["2", "0", "1"]
    assert found == {str(i): [(i, i + 1)] for i in range(3)}
    assert all(capture.releases == 1 for capture in instances)


@pytest.mark.parametrize("failure", [ValueError("decode failed")])
def test_inspection_failure_propagates_and_closes_decoders(monkeypatch, failure):
    instances = captures(monkeypatch, Barrier(2), failure)
    with pytest.raises(type(failure), match=str(failure)):
        scene_inspection.inspect_visual_sources([0, 1, 2], candidates(), scene_workers=2)
    assert len(instances) == 2 and all(capture.releases == 1 for capture in instances)


@pytest.mark.parametrize("workers", [1])
def test_first_selected_failure_wins(monkeypatch, workers):
    def fail(self, index):
        raise ValueError(f"scene {index}")

    monkeypatch.setattr(inspector.SelectedSceneInspector, "safe_spans", fail)
    with pytest.raises(ValueError, match="scene 2"):
        scene_inspection.inspect_visual_sources([2, 0, 1], candidates(), scene_workers=workers)


def test_single_worker_and_single_scene_do_not_create_pool(monkeypatch):
    instances = captures(monkeypatch)
    monkeypatch.setattr(scene_inspection, "ThreadPoolExecutor", lambda **kwargs: pytest.fail("unexpected pool"))
    scene_inspection.inspect_visual_sources([0, 1], candidates(), scene_workers=1)
    scene_inspection.inspect_visual_sources([0, 0], candidates(), scene_workers=4)
    assert scene_inspection.inspect_visual_sources([], candidates()) == {}
    assert all(capture.releases == 1 for capture in instances)


def test_interruption_closes_both_workers_and_stops_pending_scenes(monkeypatch):
    instances = captures(monkeypatch)
    started, released = Barrier(2), Event()
    seen = []

    def interrupt(self, index):
        seen.append(index)
        capture = self.capture("fake")
        if index == 0:
            original_release = capture.release

            def release():
                original_release()
                released.set()

            capture.release = release
        started.wait(timeout=5)
        if index == 0:
            raise KeyboardInterrupt("stop inspection")
        assert released.wait(5)
        return []

    monkeypatch.setattr(inspector.SelectedSceneInspector, "safe_spans", interrupt)
    with pytest.raises(KeyboardInterrupt, match="stop inspection"):
        scene_inspection.inspect_visual_sources([0, 1, 2], candidates(), scene_workers=2)
    assert sorted(seen) == [0, 1]
    assert len(instances) == 2 and all(capture.releases == 1 for capture in instances)


@pytest.mark.parametrize("workers", [2])
def test_cleanup_error_without_inspection_failure_propagates(monkeypatch, workers):
    instances = captures(monkeypatch)
    original_capture = inspector.cv2.VideoCapture

    def capture_with_failed_release(path):
        capture = original_capture(path)

        def release():
            assert capture.owner == get_ident()
            capture.releases += 1
            raise ValueError("release failed")

        capture.release = release
        return capture

    monkeypatch.setattr(inspector.cv2, "VideoCapture", capture_with_failed_release)
    with pytest.raises(ValueError, match="release failed"):
        scene_inspection.inspect_visual_sources([0, 1, 2], candidates(), scene_workers=workers)
    assert all(capture.releases == 1 for capture in instances)
