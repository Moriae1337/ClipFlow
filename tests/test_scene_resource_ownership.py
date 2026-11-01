"""Decoder cleanup and transient refinement evidence with local fakes."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.adapters import analysis, features
from clipflow.scenes.adapters import inspection as inspector
from clipflow.scenes.refinement import engine as refine


class Cancelled(BaseException):
    pass


class Capture:
    def __init__(self, error=None, opened=True):
        self.error = error
        self.opened = opened
        self.releases = 0

    def isOpened(self):
        return self.opened

    def get(self, key):
        if self.error:
            raise self.error
        return 30

    def release(self):
        self.releases += 1


def candidate(start=0, end=3):
    return CandidateSegment(asset_id="v", file_path="fake", source_start=start, source_end=end)


@pytest.mark.parametrize("error_type", [RuntimeError, Cancelled])
@pytest.mark.parametrize("operation", ["metadata", "candidates", "color", "saliency"])
def test_adapters_release_capture_on_failure_or_cancellation(monkeypatch, error_type, operation):
    capture = Capture(error_type("stop"))
    monkeypatch.setattr(analysis.cv2, "VideoCapture", lambda path: capture)
    monkeypatch.setattr(features.cv2, "VideoCapture", lambda path: capture)
    monkeypatch.setattr(analysis.os.path, "exists", lambda path: True)
    if operation == "candidates":
        monkeypatch.setattr(
            analysis, "extract_video_metadata", lambda *args, **kwargs: SimpleNamespace(fps=30)
        )
    monkeypatch.setattr(analysis, "detect_scene_changes", lambda *args, **kwargs: [(0, 1)])

    calls = {
        "metadata": lambda: analysis.extract_video_metadata("fake"),
        "candidates": lambda: analysis.extract_candidate_segments("fake"),
        "color": lambda: features.compute_segment_color_features("fake", [candidate()]),
        "saliency": lambda: features.compute_auto_ai_scores("fake", [candidate()]),
    }
    with pytest.raises(error_type, match="stop"):
        calls[operation]()
    assert capture.releases == 1


def test_metadata_releases_failed_open(monkeypatch):
    capture = Capture(opened=False)
    monkeypatch.setattr(analysis.cv2, "VideoCapture", lambda path: capture)
    monkeypatch.setattr(features.cv2, "VideoCapture", lambda path: capture)
    monkeypatch.setattr(analysis.os.path, "exists", lambda path: True)
    with pytest.raises(ValueError, match="Failed to open"):
        analysis.extract_video_metadata("fake")
    assert capture.releases == 1


def test_refiner_releases_failed_open(monkeypatch):
    capture = Capture(opened=False)
    monkeypatch.setattr(inspector.cv2, "VideoCapture", lambda path: capture)
    refiner = refine.SelectedShotRefiner([candidate()])
    with pytest.raises(ValueError, match="Cannot inspect"):
        refiner._inspection.capture("fake")
    refiner.close()
    assert capture.releases == 1


def plan_with_clips(count=1):
    return SimpleNamespace(
        clips=[
            SimpleNamespace(source_start=0, source_end=1, timeline_start=i, timeline_end=i + 1)
            for i in range(count)
        ]
    )


def test_decisions_track_repeated_occurrences_and_replacement(monkeypatch):
    plan = plan_with_clips(3)
    refiner = refine.SelectedShotRefiner([candidate(), candidate(3, 6)])
    windows = iter([(0, 1), (1, 2), None, (3, 4)])
    monkeypatch.setattr(refiner, "_best_range", lambda *args: next(windows))
    refiner.refine(plan, [0, 0, 0])
    records = [asdict(item) for item in refiner.decisions]
    assert [item["clip_index"] for item in records] == [0, 1, 2]
    assert [item["original_index"] for item in records] == [0, 0, 0]
    assert [item["chosen_index"] for item in records] == [0, 0, 1]
    assert [item["outcome"] for item in records] == ["retained", "shifted", "replaced"]
    assert [item["before_range"] for item in records] == [(0, 1)] * 3
    assert [item["after_range"] for item in records] == [(0, 1), (1, 2), (3, 4)]
    assert [(clip.timeline_start, clip.timeline_end) for clip in plan.clips] == [(0, 1), (1, 2), (2, 3)]


@pytest.mark.parametrize("failure", [ValueError("decode"), Cancelled("stop")])
def test_wrapper_serializes_decisions_and_closes_on_inspection_failure(monkeypatch, failure):
    capture = Capture()
    monkeypatch.setattr(inspector.cv2, "VideoCapture", lambda path: capture)

    def fail(self, *args):
        self._inspection.capture("fake")
        raise failure

    monkeypatch.setattr(refine.SelectedShotRefiner, "_best_range", fail)
    attributes = []
    monkeypatch.setattr(refine, "annotate_trace", lambda **kwargs: attributes.append(kwargs))
    plan = plan_with_clips()
    if isinstance(failure, Cancelled):
        with pytest.raises(Cancelled):
            refine.refine_selected_shots(plan, [candidate()], [0])
    else:
        assert refine.refine_selected_shots(plan, [candidate()], [0]) is plan
    assert capture.releases == 1
    record = attributes[-1]["refinement_decisions"][0]
    assert record["before_range"] == record["after_range"] == (0, 1)
    assert record["reason"] == (
        "inspection_interrupted" if isinstance(failure, Cancelled) else "inspection_failed"
    )


@pytest.mark.parametrize("error_type", [RuntimeError, Cancelled])
def test_refiner_releases_when_open_check_raises(monkeypatch, error_type):
    capture = Capture()

    def fail():
        raise error_type("open check")

    capture.isOpened = fail
    monkeypatch.setattr(inspector.cv2, "VideoCapture", lambda path: capture)
    with pytest.raises(error_type, match="open check"):
        refine.SelectedShotRefiner([candidate()])._inspection.capture("fake")
    assert capture.releases == 1


def test_invalid_and_unresolved_decisions_retain_ranges(monkeypatch):
    plan = plan_with_clips(2)
    refiner = refine.SelectedShotRefiner([candidate()])
    monkeypatch.setattr(refiner, "_best_range", lambda *args: None)
    refiner.refine(plan, [-1, 0])
    assert [item.reason for item in refiner.decisions] == ["invalid_candidate", "unresolved_cut"]
    assert all(item.outcome == "retained" for item in refiner.decisions)
    assert all(item.before_range == item.after_range == (0, 1) for item in refiner.decisions)
    assert refiner.stats.unresolved_cuts == 1


def test_decisions_are_serializable_in_actual_refinement_trace(monkeypatch):
    import json

    from clipflow.tracing import trace_run

    monkeypatch.setattr(refine.SelectedShotRefiner, "_best_range", lambda *args: (1, 2))
    with trace_run("fake refinement") as recorder:
        plan = plan_with_clips()
        assert refine.refine_selected_shots(plan, [candidate()], [0]) is plan
    span = next(item for item in recorder.spans if item.name == "video.refine_selected_shots")
    record = json.loads(json.dumps(span.attributes))["refinement_decisions"][0]
    assert record == {
        "clip_index": 0,
        "original_index": 0,
        "chosen_index": 0,
        "before_range": [0, 1],
        "after_range": [1, 2],
        "outcome": "shifted",
        "reason": "stable_window",
    }


@pytest.mark.parametrize("primary", [RuntimeError("decode failed"), KeyboardInterrupt("cancelled")])
@pytest.mark.parametrize("operation", ["metadata", "candidates", "color", "saliency"])
def test_cleanup_failure_preserves_active_primary_error(monkeypatch, primary, operation):
    capture = Capture(primary)

    def fail_release():
        capture.releases += 1
        raise RuntimeError("cleanup failed")

    capture.release = fail_release
    monkeypatch.setattr(analysis.cv2, "VideoCapture", lambda path: capture)
    monkeypatch.setattr(features.cv2, "VideoCapture", lambda path: capture)
    monkeypatch.setattr(analysis.os.path, "exists", lambda path: True)
    if operation == "candidates":
        monkeypatch.setattr(
            analysis, "extract_video_metadata", lambda *args, **kwargs: SimpleNamespace(fps=30)
        )
    monkeypatch.setattr(analysis, "detect_scene_changes", lambda *args, **kwargs: [(0, 1)])

    calls = {
        "metadata": lambda: analysis.extract_video_metadata("fake"),
        "candidates": lambda: analysis.extract_candidate_segments("fake"),
        "color": lambda: features.compute_segment_color_features("fake", [candidate()]),
        "saliency": lambda: features.compute_auto_ai_scores("fake", [candidate()]),
    }
    with pytest.raises(type(primary)) as raised:
        calls[operation]()
    assert raised.value is primary
    assert capture.releases == 1


def test_failed_refiner_open_preserves_value_error_when_release_fails(monkeypatch):
    capture = Capture(opened=False)

    def fail_release():
        capture.releases += 1
        raise RuntimeError("cleanup failed")

    capture.release = fail_release
    monkeypatch.setattr(inspector.cv2, "VideoCapture", lambda path: capture)
    with pytest.raises(ValueError, match="Cannot inspect"):
        refine.SelectedShotRefiner([candidate()])._inspection.capture("fake")
    assert capture.releases == 1


@pytest.mark.parametrize("primary", [None, RuntimeError("decode failed"), KeyboardInterrupt("cancelled")])
def test_refiner_close_attempts_all_captures_and_clears_ownership(primary):
    first = Capture()
    second = Capture()
    cleanup_error = RuntimeError("cleanup failed")

    def fail_release():
        first.releases += 1
        raise cleanup_error

    first.release = fail_release
    refiner = refine.SelectedShotRefiner([candidate()])
    refiner._inspection.captures = {"first": first, "second": second}
    if primary is None:
        with pytest.raises(RuntimeError) as raised:
            refiner.close()
        assert raised.value is cleanup_error
    else:
        with pytest.raises(type(primary)) as raised:
            try:
                raise primary
            finally:
                refiner.close()
        assert raised.value is primary
    assert first.releases == second.releases == 1
    assert refiner._inspection.captures == {}
    refiner.close()


@pytest.mark.parametrize("stage", ["read", "resize"])
@pytest.mark.parametrize("primary", [RuntimeError("decode failed"), KeyboardInterrupt("cancelled")])
def test_frame_processing_error_survives_cleanup_failure(monkeypatch, stage, primary):
    capture = Capture()

    def fail(*args):
        raise primary

    def fail_release():
        capture.releases += 1
        raise RuntimeError("cleanup failed")

    capture.release = fail_release
    capture.set = lambda *args: None
    capture.read = fail if stage == "read" else lambda: (True, object())
    monkeypatch.setattr(features.cv2, "VideoCapture", lambda path: capture)
    if stage == "resize":
        monkeypatch.setattr(features.cv2, "resize", fail)
    with pytest.raises(type(primary)) as raised:
        features.compute_segment_color_features("fake", [candidate()])
    assert raised.value is primary
    assert capture.releases == 1
