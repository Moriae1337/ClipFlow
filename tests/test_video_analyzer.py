import os
import tempfile
import cv2
import numpy as np
import pytest

from clipflow.scenes.adapters.analysis import (
    extract_video_metadata,
    calculate_frame_motion,
    calculate_frame_sharpness,
    detect_scene_changes,
    extract_candidate_segments,
)
from clipflow.contracts.media import MediaAsset, CandidateSegment


def test_adaptive_boundaries_preserve_short_shots(tmp_path):
    path = str(tmp_path / "short_shots.mp4")
    fps = 60.0
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    assert writer.isOpened()
    try:
        for color, count in [((180, 20, 20), 30), ((20, 70, 20), 9), ((20, 20, 180), 30)]:
            for _ in range(count):
                writer.write(np.full((120, 160, 3), color, dtype=np.uint8))
    finally:
        writer.release()

    scenes = detect_scene_changes(path)
    assert len(scenes) == 3
    expected = [(0.0, 0.5), (0.5, 0.65), (0.65, 1.15)]
    for actual, wanted in zip(scenes, expected):
        assert actual == pytest.approx(wanted, abs=1 / fps)

    candidates = extract_candidate_segments(path)
    assert len(candidates) == 2
    assert (candidates[0].source_start, candidates[0].source_end) == pytest.approx(expected[0])
    assert (candidates[1].source_start, candidates[1].source_end) == pytest.approx(expected[2])

    chunks = detect_scene_changes(path, max_segment_dur=0.2)
    assert chunks[0][0] == 0.0
    assert chunks[-1][1] == pytest.approx(1.15)
    assert all(end - start <= 0.2 + 1e-6 for start, end in chunks)
    assert all(left[1] == pytest.approx(right[0]) for left, right in zip(chunks, chunks[1:]))
    assert not any(start < 0.5 < end or start < 0.65 < end for start, end in chunks)


def test_adaptive_detection_keeps_video_without_cuts(tmp_path):
    path = str(tmp_path / "one_shot.mp4")
    create_synthetic_video(path, duration_sec=1.0, fps=30.0)
    assert detect_scene_changes(path) == pytest.approx([(0.0, 1.0)])


def create_synthetic_video(file_path: str, duration_sec: float = 4.0, fps: float = 30.0):
    """
    Generate synthetic video with moving shapes to test motion and sharpness.
    """
    width, height = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(file_path, fourcc, fps, (width, height))

    total_frames = int(duration_sec * fps)
    for i in range(total_frames):
        # Create black frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Draw a moving white circle across the screen
        x_pos = int((i / total_frames) * (width - 40)) + 20
        cv2.circle(frame, (x_pos, 120), 20, (255, 255, 255), -1)

        # On frame 60 (at 2s), introduce a sudden scene cut (solid white screen)
        if 60 <= i < 65:
            frame = np.full((height, width, 3), 255, dtype=np.uint8)

        out.write(frame)

    out.release()


def test_extract_video_metadata():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        create_synthetic_video(tmp_path, duration_sec=3.0, fps=30.0)
        metadata = extract_video_metadata(tmp_path, asset_id="test_video")

        assert isinstance(metadata, MediaAsset)
        assert metadata.id == "test_video"
        assert abs(metadata.duration - 3.0) < 0.2
        assert metadata.width == 320
        assert metadata.height == 240
        assert metadata.fps == 30.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_frame_motion_and_sharpness():
    frame1 = np.zeros((100, 100), dtype=np.uint8)
    frame2 = np.zeros((100, 100), dtype=np.uint8)

    # Identical frames -> 0 motion
    motion_zero = calculate_frame_motion(frame1, frame2)
    assert motion_zero == 0.0

    # Draw sharp white box on frame2 -> high motion & sharpness
    cv2.rectangle(frame2, (20, 20), (80, 80), 255, -1)
    motion_high = calculate_frame_motion(frame1, frame2)
    sharpness = calculate_frame_sharpness(frame2)

    assert motion_high > 0.1
    assert sharpness > 0.1


def test_extract_candidate_segments():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        create_synthetic_video(tmp_path, duration_sec=4.0, fps=30.0)
        candidates = extract_candidate_segments(tmp_path, asset_id="synth_01", target_segment_dur=2.0)

        assert len(candidates) >= 1
        for cand in candidates:
            assert isinstance(cand, CandidateSegment)
            assert cand.asset_id == "synth_01"
            assert cand.duration > 0
            assert 0.0 <= cand.motion_score <= 1.0
            assert 0.0 <= cand.quality_score <= 1.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
