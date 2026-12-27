"""Window shot detection retains measured motion and refuses incomplete or ambiguous sources."""


import cv2
import numpy as np
import pytest

from clipflow.source.scenes import shot_windows
from clipflow.source.scenes.shot_windows import analyze_source_windows


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "motion.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (128, 96))
    assert writer.isOpened()
    for frame_number in range(36):
        frame = np.zeros((96, 128, 3), dtype=np.uint8)
        left = frame_number % 80
        cv2.rectangle(frame, (left, 24), (left + 24, 64), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_candidate_summary_matches_its_motion_profile(video):
    measured = analyze_source_windows(video, "source")
    assert measured == analyze_source_windows(video, "source", window_seconds=0.75)
    assert measured.complete is True
    assert len(measured.candidates) == len(measured.motion_profiles) == 1
    (candidate,), (profile,) = measured.candidates, measured.motion_profiles
    assert profile.complete is True and profile.fps == 12
    assert candidate.motion_score == pytest.approx(np.mean([s.score for s in profile.samples]))
    assert candidate.peak_motion_time == max(profile.samples, key=lambda s: s.score).time


def test_partial_decode_cannot_produce_an_analysis(video, monkeypatch):
    class ShortReader(shot_windows.VideoReader):
        def next_frame(self):
            return None if self.position >= 4 else super().next_frame()

    with monkeypatch.context() as patch:
        patch.setattr(shot_windows, "VideoReader", ShortReader)
        with pytest.raises(ValueError, match="Incomplete window decode"):
            analyze_source_windows(video, "source")
    with pytest.raises(ValueError, match="Incomplete window decode"):
        shot_windows.analyze_window(0, path=str(video), size=400, fps=12.0, frame_count=400,
                                    signature=shot_windows.source_signature(video), threads=1)


@pytest.mark.parametrize("window", [1])
def test_both_resize_paths_measure_the_same_picture(tmp_path, monkeypatch, window):
    video = tmp_path / "pan.mp4"
    texture = cv2.GaussianBlur(np.random.default_rng(5).integers(0, 256, (360, 800, 3), np.uint8), (0, 0), 9)
    texture = cv2.normalize(texture, None, 20, 235, cv2.NORM_MINMAX)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (640, 360))
    for index in range(36):
        writer.write((texture if index < 20 else 255 - texture)[:, 3 * index:3 * index + 640].copy())
    writer.release()
    planes = analyze_source_windows(video, "source", window_seconds=window)
    monkeypatch.setattr(shot_windows, "_can_shrink_planes", lambda frame: False)
    capture = analyze_source_windows(video, "source", window_seconds=window)
    assert len(planes.candidates) == 2
    assert [(c.source_start, c.source_end) for c in planes.candidates] == [
        (c.source_start, c.source_end) for c in capture.candidates]
    for left, right in zip(planes.motion_profiles, capture.motion_profiles):
        assert [s.time for s in left.samples] == [s.time for s in right.samples]
        np.testing.assert_allclose([s.score for s in left.samples], [s.score for s in right.samples], atol=0.03)
