"""Concurrent inspection retains ordered decisions and decoder ownership."""

from dataclasses import asdict
from threading import Barrier, Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.adapters import inspection as inspector
from clipflow.scenes.refinement import engine as refine
from clipflow.scenes.refinement.motion_window import MotionProfile
from clipflow.tracing import trace_run


def candidates():
    return [
        CandidateSegment(asset_id="v", file_path="fake", source_start=i, source_end=i + 1) for i in range(3)
    ]


def plan():
    return SimpleNamespace(
        clips=[
            SimpleNamespace(source_start=i, source_end=i + 0.6, timeline_start=n, timeline_end=n + 0.6)
            for n, i in enumerate([0, 1, 0, 2])
        ]
    )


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


def test_two_inspectors_overlap_and_match_sequential_results(monkeypatch):
    serial_captures = captures(monkeypatch)
    serial, serial_plan = refine.SelectedShotRefiner(candidates()), plan()
    try:
        serial.refine(serial_plan, [0, 1, 0, 2], parallel=False)
    finally:
        serial.close()
    assert len(serial_captures) == 1 and serial_captures[0].releases == 1

    parallel_captures = captures(monkeypatch, Barrier(2))
    concurrent, concurrent_plan = refine.SelectedShotRefiner(candidates()), plan()
    with trace_run("inspection") as recorder:
        try:
            concurrent.refine(concurrent_plan, [0, 1, 0, 2], parallel=True, scene_workers=2)
        finally:
            concurrent.close()
    assert len(parallel_captures) == 2
    assert len({capture.owner for capture in parallel_captures}) == 2
    assert all(capture.owner != get_ident() and capture.releases == 1 for capture in parallel_captures)
    assert vars(concurrent_plan) == vars(serial_plan)
    assert concurrent.decisions == serial.decisions
    assert asdict(concurrent.stats) == asdict(serial.stats)
    assert concurrent.stats.inspected_scenes == 3
    for index in range(3):
        np.testing.assert_array_equal(
            concurrent._inspection.profiles[index].times, serial._inspection.profiles[index].times
        )
        np.testing.assert_array_equal(
            concurrent._inspection.profiles[index].activity, serial._inspection.profiles[index].activity
        )
    inspections = [span for span in recorder.spans if span.name == "video.inspect_selected_scene"]
    assert {span.attributes["candidate_id"] for span in inspections} == {0, 1, 2}


@pytest.mark.parametrize("failure", [ValueError("decode failed"), RuntimeError("decoder failed")])
def test_prepared_errors_keep_decision_order_and_close_decoders(monkeypatch, failure):
    instances = captures(monkeypatch, Barrier(2), failure)
    refiner, edit = refine.SelectedShotRefiner(candidates()), plan()
    try:
        if isinstance(failure, ValueError):
            refiner.refine(edit, [0, 1, 0, 2], parallel=True, scene_workers=2)
            assert refiner.decisions[1].reason == "inspection_failed"
            assert refiner.stats.inspection_errors == 1
        else:
            with pytest.raises(RuntimeError, match="decoder failed"):
                refiner.refine(edit, [0, 1, 0, 2], parallel=True, scene_workers=2)
            assert [decision.clip_index for decision in refiner.decisions] == [0, 1]
    finally:
        refiner.close()
    assert all(capture.releases == 1 for capture in instances)


def test_sequential_and_single_scene_do_not_create_pool(monkeypatch):
    instances = captures(monkeypatch)
    monkeypatch.setattr(refine, "ThreadPoolExecutor", lambda **kwargs: pytest.fail("unexpected pool"))
    for parallel, selected in [(False, [0, 1]), (True, [0, 0]), (True, [-1, -1])]:
        refiner = refine.SelectedShotRefiner(candidates())
        try:
            refiner.refine(plan(), selected, parallel=parallel)
        finally:
            refiner.close()
    assert all(capture.releases == 1 for capture in instances)


def test_replacements_reserve_alternatives_in_original_clip_order(monkeypatch):
    scenes = candidates() + [CandidateSegment(asset_id="v", file_path="fake", source_start=3, source_end=4)]

    def inspect(self, index):
        if index not in self.spans:
            self.stats.inspected_scenes += 1
            self.spans[index] = [(0, 0.4), (0.6, 1)] if index == 0 else [(index, index + 1)]
            self.edges[index] = (index, index + 1)
            self.profiles[index] = MotionProfile(np.array([]), np.zeros((0, 12)), np.array([]), np.array([]))
        return self.spans[index]

    monkeypatch.setattr(inspector.SelectedSceneInspector, "stable_spans", inspect)
    results = []
    for parallel in (False, True):
        refiner, edit = refine.SelectedShotRefiner(scenes), plan()
        refiner.refine(edit, [0, 0, 1], parallel=parallel)
        assert [decision.chosen_index for decision in refiner.decisions] == [2, 3, 1]
        results.append((edit, refiner.decisions, refiner.stats))
        refiner.close()
    assert results[0] == results[1]


@pytest.mark.parametrize("parallel", [False, True])
def test_inspection_error_survives_decoder_cleanup_error(monkeypatch, parallel):
    instances = captures(monkeypatch)

    def fail(self, index):
        capture = self.capture("fake")

        def fail_release():
            capture.releases += 1
            raise ValueError("release failed")

        capture.release = fail_release
        raise RuntimeError("inspection failed")

    monkeypatch.setattr(inspector.SelectedSceneInspector, "stable_spans", fail)
    with pytest.raises(RuntimeError, match="inspection failed"):
        refine.refine_selected_shots(plan(), candidates(), [0, 1, 0, 2], parallel=parallel)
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

    monkeypatch.setattr(inspector.SelectedSceneInspector, "stable_spans", interrupt)
    with pytest.raises(KeyboardInterrupt, match="stop inspection"):
        refine.refine_selected_shots(plan(), candidates(), [0, 1, 0, 2], parallel=True, scene_workers=2)
    assert sorted(seen) == [0, 1]
    assert len(instances) == 2 and all(capture.releases == 1 for capture in instances)


def test_repeated_failed_scene_is_retried_in_both_modes(monkeypatch):
    instances = captures(monkeypatch, failure=ValueError("decode failed"))
    results = []
    for parallel in (False, True):
        refiner, edit = refine.SelectedShotRefiner(candidates()), plan()
        try:
            refiner.refine(edit, [1, 1, 2], parallel=parallel)
        finally:
            refiner.close()
        assert refiner.stats.inspection_errors == 2
        results.append((edit, refiner.decisions, refiner.stats))
    assert results[0] == results[1]
    assert all(capture.releases == 1 for capture in instances)


@pytest.mark.parametrize("parallel", [False, True])
def test_cleanup_error_without_inspection_failure_propagates(monkeypatch, parallel):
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
        refine.refine_selected_shots(plan(), candidates(), [0, 1, 0, 2], parallel=parallel)
    assert all(capture.releases == 1 for capture in instances)
