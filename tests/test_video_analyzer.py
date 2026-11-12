"""Shared metadata, motion and sharpness helpers plus window shot detection on synthetic video."""

import cv2
import numpy as np
import pytest

from clipflow.contracts.media import CandidateSegment, MediaAsset
from clipflow.scenes.adapters.analysis import (
    calculate_frame_motion,
    calculate_frame_sharpness,
    extract_video_metadata,
)
from clipflow.scenes.adapters.windows import analyze_source_windows


def write_blocks(path, fps, blocks, size=(160, 120)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    try:
        for color, count in blocks:
            for _ in range(count):
                writer.write(np.full((size[1], size[0], 3), color, dtype=np.uint8))
    finally:
        writer.release()
    return path


def create_synthetic_video(file_path, duration_sec=4.0, fps=30.0):
    """Generate a moving circle with a brief white flash at 2 s."""
    width, height = 320, 240
    out = cv2.VideoWriter(str(file_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    total_frames = int(duration_sec * fps)
    for i in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.circle(frame, (int((i / total_frames) * (width - 40)) + 20, 120), 20, (255, 255, 255), -1)
        if 60 <= i < 65:
            frame = np.full((height, width, 3), 255, dtype=np.uint8)
        out.write(frame)
    out.release()
    return file_path


def test_window_detection_keeps_real_shots_and_drops_flashes(tmp_path):
    path = write_blocks(
        tmp_path / "short_shots.mp4", 60.0, [((180, 20, 20), 30), ((20, 70, 20), 9), ((20, 20, 180), 30)]
    )
    candidates = analyze_source_windows(path, "source").candidates
    # The 9-frame (0.15 s) middle shot is below the 0.3 s minimum and is dropped.
    assert [(c.source_start, c.source_end) for c in candidates] == [
        pytest.approx((0.0, 0.5), abs=1 / 60),
        pytest.approx((0.65, 1.15), abs=1 / 60),
    ]


def test_window_edges_never_become_cuts(tmp_path):
    path = write_blocks(tmp_path / "two_shots.mp4", 30.0, [((180, 20, 20), 45), ((20, 20, 180), 45)])
    whole = analyze_source_windows(path, "source", window_seconds=60).candidates
    tiny = analyze_source_windows(path, "source", window_seconds=0.4, workers=4).candidates
    assert [(c.source_start, c.source_end) for c in tiny] == [(c.source_start, c.source_end) for c in whole]
    assert len(whole) == 2


def test_video_without_cuts_is_one_shot(tmp_path):
    path = write_blocks(tmp_path / "one_shot.mp4", 30.0, [((90, 90, 90), 30)])
    (candidate,) = analyze_source_windows(path, "source").candidates
    assert (candidate.source_start, candidate.source_end) == pytest.approx((0.0, 1.0))


def test_window_candidates_carry_motion_and_quality(tmp_path):
    path = create_synthetic_video(tmp_path / "synthetic.mp4")
    candidates = analyze_source_windows(path, "synth_01", window_seconds=1).candidates
    assert candidates
    for cand in candidates:
        assert isinstance(cand, CandidateSegment)
        assert cand.asset_id == "synth_01"
        assert cand.duration > 0
        assert 0.0 <= cand.motion_score <= 1.0
        assert 0.0 <= cand.quality_score <= 1.0


def test_extract_video_metadata(tmp_path):
    path = create_synthetic_video(tmp_path / "meta.mp4", duration_sec=3.0, fps=30.0)
    metadata = extract_video_metadata(str(path), asset_id="test_video")
    assert isinstance(metadata, MediaAsset)
    assert metadata.id == "test_video"
    assert abs(metadata.duration - 3.0) < 0.2
    assert (metadata.width, metadata.height, metadata.fps) == (320, 240, 30.0)


def test_frame_motion_and_sharpness():
    frame1 = np.zeros((100, 100), dtype=np.uint8)
    frame2 = np.zeros((100, 100), dtype=np.uint8)
    assert calculate_frame_motion(frame1, frame2) == 0.0
    cv2.rectangle(frame2, (20, 20), (80, 80), 255, -1)
    assert calculate_frame_motion(frame1, frame2) > 0.1
    assert calculate_frame_sharpness(frame2) > 0.1
