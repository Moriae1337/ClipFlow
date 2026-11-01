"""Frozen source-clock and sampling behavior with synthetic decoding only."""

from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.adapters import inspection as inspector
from clipflow.scenes.adapters.cards import (
    sample_description_times,
    sample_scene_times,
    sample_trim_times,
)
from clipflow.scenes.refinement import engine as refine
from clipflow.scenes.refinement.motion_window import MotionProfile


def candidate(start=1, end=2, peak=None):
    return CandidateSegment(
        asset_id="v", file_path="fake", source_start=start, source_end=end, peak_motion_time=peak
    )


def fake_refiner(monkeypatch, frames, fps=30, frame_count=70):
    class Capture:
        position = 0

        def get(self, key):
            return fps if key == inspector.cv2.CAP_PROP_FPS else frame_count

        def set(self, key, value):
            self.position = value

        def read(self):
            value = frames.get(self.position)
            self.position += 1
            return (value is not None, value)

    class Builder:
        def __init__(self):
            self.times = []

        def add(self, timestamp, gray):
            self.times.append(timestamp)

        def build(self):
            return MotionProfile(
                np.array(self.times),
                np.zeros((len(self.times), 12)),
                np.zeros(len(self.times)),
                np.ones(len(self.times)),
            )

    monkeypatch.setattr(inspector, "MotionProfileBuilder", Builder)
    monkeypatch.setattr(inspector.cv2, "resize", lambda frame, size: frame)
    monkeypatch.setattr(inspector.cv2, "cvtColor", lambda frame, code: frame)
    monkeypatch.setattr(inspector.cv2, "absdiff", lambda a, b: np.abs(a.astype(float) - b.astype(float)))
    result = refine.SelectedShotRefiner([candidate()])
    monkeypatch.setattr(result._inspection, "capture", lambda path: Capture())
    result._inspection._edge_refiner = SimpleNamespace(refine=lambda start, end, *args: (start, end))
    return result


def test_source_decode_cut_guards_and_profile_use_absolute_clock(monkeypatch):
    frames = {i: np.full((2, 2), 0 if i < 45 else 100, dtype=np.uint8) for i in range(70)}
    result = fake_refiner(monkeypatch, frames)
    assert result._inspection.stable_spans(0) == [(1, 44 / 30), (46 / 30, 2)]
    assert result._inspection.profiles[0].times.tolist() == [i / 30 for i in range(30, 60)]
    assert result._inspection.stable_spans(0) is result._inspection.spans[0]
    assert result.stats.inspected_scenes == 1


def test_single_frame_flash_does_not_split_a_source_span(monkeypatch):
    frames = {i: np.full((2, 2), 100 if i == 45 else 0, dtype=np.uint8) for i in range(70)}
    assert fake_refiner(monkeypatch, frames)._inspection.stable_spans(0) == [(1, 2)]


def test_existing_refinement_threshold_patch_seam_is_preserved(monkeypatch):
    frames = {i: np.full((2, 2), 0 if i < 45 else 100, dtype=np.uint8) for i in range(70)}
    monkeypatch.setattr(inspector, "JUMP_THRESHOLD", 3.0)
    assert fake_refiner(monkeypatch, frames)._inspection.stable_spans(0) == [(1, 2)]


@pytest.mark.parametrize("fps", [0, float("nan"), float("inf")])
def test_invalid_decoded_frame_rate_keeps_thirty_fps_fallback(monkeypatch, fps):
    frames = {i: np.zeros((2, 2)) for i in range(70)}
    result = fake_refiner(monkeypatch, frames, fps=fps)
    assert result._inspection.stable_spans(0) == [(1, 2)]
    assert result._inspection.profiles[0].times.tolist() == [i / 30 for i in range(30, 60)]


def test_incomplete_decode_does_not_publish_profile_or_spans(monkeypatch):
    result = fake_refiner(monkeypatch, {i: np.zeros((2, 2)) for i in range(50)})
    with pytest.raises(ValueError, match="Incomplete decode of selected scene 0"):
        result._inspection.stable_spans(0)
    assert not result._inspection.profiles and not result._inspection.spans


def test_accepted_edges_and_final_endpoint_reservation(monkeypatch):
    result = refine.SelectedShotRefiner([candidate(end=4)])
    monkeypatch.setattr(result._inspection, "stable_spans", lambda index: [(1, 4)])
    result._inspection.edges[0] = (1.2, 3.8)
    result._inspection.profiles[0] = MotionProfile(
        np.array([]), np.zeros((0, 12)), np.array([]), np.array([])
    )
    assert result._best_range(0, 1, 1) == (1.2, 2.2)
    assert result._best_range(0, 1, 1, preserve_end=True) == (2.8, 3.8)
    assert result._best_range(0, 2.8, 1) == (1, 3.8)


def test_exact_trim_rounding_and_bounded_description_anchors():
    selected = candidate(10.000000001, 14.000000001, 12.4)
    assert sample_trim_times(selected, 30) == (10, 359 / 30, 419 / 30)
    assert sample_description_times(selected, 30, 7) == [
        304 / 30,
        319 / 30,
        349 / 30,
        12.4,
        379 / 30,
        409 / 30,
        416 / 30,
    ]
    assert sample_scene_times(candidate(1, 2, 10)) == (1.12, 1.5, 1.88)


def test_card_defaults_still_bind_cache_image_settings():
    from inspect import signature

    from clipflow.scenes.adapters.cards import create_scene_cards
    from clipflow.scenes.settings import (
        SCENE_CARD_HEIGHT,
        SCENE_CARD_JPEG_QUALITY,
        SCENE_CARD_WIDTH,
    )

    parameters = signature(create_scene_cards).parameters
    assert parameters["width"].default == SCENE_CARD_WIDTH == 768
    assert parameters["height"].default == SCENE_CARD_HEIGHT == 256
    assert parameters["jpeg_quality"].default == SCENE_CARD_JPEG_QUALITY == 82
