"""Frozen source-clock and sampling behavior with synthetic decoding only."""

from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.source.scenes import span_decoder as inspector
from clipflow.source.scenes.shot_bounds import card_times


def candidate(start=1, end=2, peak=None):
    return CandidateSegment(
        asset_id="v", file_path="fake", source_start=start, source_end=end, peak_motion_time=peak
    )


def fake_inspector(monkeypatch, frames, fps=30, frame_count=70):
    class Capture:
        position = 0

        def __init__(self):
            self.fps = fps
            self.frame_count = frame_count

        def seek_frame(self, value):
            self.position = value
            return True

        def read(self):
            value = frames.get(self.position)
            self.position += 1
            return (value is not None, value)

    monkeypatch.setattr(inspector.cv2, "resize", lambda frame, size: frame)
    monkeypatch.setattr(inspector.cv2, "cvtColor", lambda frame, code: frame)
    monkeypatch.setattr(inspector.cv2, "absdiff", lambda a, b: np.abs(a.astype(float) - b.astype(float)))
    result = inspector.SelectedSceneInspector([candidate()])
    monkeypatch.setattr(result, "capture", lambda path: Capture())
    result._edge_refiner = SimpleNamespace(refine=lambda start, end, *args: (start, end))
    return result


def test_source_decode_cut_guards_use_absolute_clock(monkeypatch):
    frames = {i: np.full((2, 2), 0 if i < 45 else 100, dtype=np.uint8) for i in range(70)}
    result = fake_inspector(monkeypatch, frames)
    assert result.safe_spans(0) == [(1, 44 / 30), (46 / 30, 2)]


def test_single_frame_flash_does_not_split_a_source_span(monkeypatch):
    frames = {i: np.full((2, 2), 100 if i == 45 else 0, dtype=np.uint8) for i in range(70)}
    assert fake_inspector(monkeypatch, frames).safe_spans(0) == [(1, 2)]


def test_invalid_decoded_frame_rate_keeps_thirty_fps_fallback(monkeypatch, subtests):
    frames = {i: np.zeros((2, 2)) for i in range(70)}
    for fps in [0, -1, float("nan"), float("inf")]:
        with subtests.test(fps=fps):
            result = fake_inspector(monkeypatch, frames, fps=fps)
            assert result.safe_spans(0) == [(1, 2)]


def test_incomplete_decode_is_rejected(monkeypatch):
    result = fake_inspector(monkeypatch, {i: np.zeros((2, 2)) for i in range(50)})
    with pytest.raises(ValueError, match="Incomplete decode of selected scene 0"):
        result.safe_spans(0)


def test_exact_trim_rounding_and_scene_anchors():
    selected = candidate(10.000000001, 14.000000001, 12.4)
    assert card_times(selected, 30, middle_only=True) == (359 / 30,)
    assert card_times(candidate(1, 1.08, 10), 25, middle_only=False) == pytest.approx((1.02, 1.04, 1.06))


def test_failed_inspector_open_preserves_value_error_when_release_fails(monkeypatch):
    from unittest.mock import Mock

    capture = Mock()
    capture.opened = False
    capture.release.side_effect = RuntimeError("cleanup failed")
    monkeypatch.setattr(inspector, "VideoReader", lambda path: capture)
    with pytest.raises(ValueError, match="Cannot inspect"):
        inspector.SelectedSceneInspector([candidate()]).capture("fake")
    capture.release.assert_called_once_with()
