"""Video analysis and candidate segment extraction module."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from typing import Optional

import cv2
import numpy as np

from clipflow.contracts.media import CandidateSegment, MediaAsset
from clipflow.contracts.source_analysis import (
    MotionSample,
    SourceAnalysis,
    SourceMotionProfile,
)
from clipflow.scenes.settings import (
    DEFAULT_ADAPTIVE_THRESHOLD,
    MIN_CANDIDATE_DURATION,
    OPTICAL_FLOW_BASE_SPEED,
    SHARPNESS_PROXY_SCALE_FACTOR,
)
from clipflow.tracing import annotate_trace, traced

logger = logging.getLogger(__name__)


def release_capture(capture: cv2.VideoCapture) -> None:
    """Release once, preserving any exception already propagating to cleanup."""
    active_error = sys.exc_info()[0] is not None
    try:
        capture.release()
    except BaseException:
        if not active_error:
            raise


def extract_video_metadata(file_path: str, asset_id: str = "video_01") -> MediaAsset:
    """Read video dimensions, frame rate, and duration.

    :param file_path: Path to video media file.
    :param asset_id: Identifier for created MediaAsset.
    :returns: Metadata with duration in seconds; missing frame rate defaults to 30 fps.
    :raises ValueError: If the video cannot be opened.
    :raises FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Video file '{file_path}' not found.")

    cap = cv2.VideoCapture(file_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file '{file_path}'.")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        release_capture(cap)

    if fps <= 0:
        fps = 30.0

    duration = float(total_frames / fps) if total_frames > 0 else 0.1

    return MediaAsset(
        id=asset_id,
        file_path=file_path,
        duration=max(0.1, duration),
        fps=fps,
        width=width,
        height=height,
        has_audio=False,
    )


def calculate_frame_motion(prev_frame: np.ndarray, curr_frame: np.ndarray) -> float:
    """Estimate motion intensity from consecutive grayscale frames.

    :param prev_frame: Previous grayscale video frame.
    :param curr_frame: Current grayscale video frame.
    :returns: Normalized optical-flow score between 0 and 1.
    """
    flow = cv2.calcOpticalFlowFarneback(  # type: ignore[call-overload]
        prev=prev_frame,
        next=curr_frame,
        flow=None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    mean_mag = float(np.mean(mag))

    angle_std = float(np.std(ang))
    direction_factor = min(1.0, angle_std / 90.0)

    base_score = min(1.0, mean_mag / OPTICAL_FLOW_BASE_SPEED)
    motion_score = base_score * (0.5 + 0.5 * direction_factor)
    return min(1.0, max(0.0, motion_score))


def calculate_frame_sharpness(frame: np.ndarray) -> float:
    """Estimate normalized sharpness from Laplacian variance.

    :param frame: Grayscale video frame.
    :returns: Normalized sharpness score between 0 and 1.
    """
    laplacian = cv2.Laplacian(frame, cv2.CV_64F)
    laplacian_var = float(laplacian.var())
    sharpness_score = min(1.0, laplacian_var / SHARPNESS_PROXY_SCALE_FACTOR)
    return sharpness_score


@traced("video.detect_scene_changes")
def detect_scene_changes(
    file_path: str,
    threshold: float = DEFAULT_ADAPTIVE_THRESHOLD,
    max_segment_dur: Optional[float] = None,
) -> list[tuple[float, float]]:
    """Detect shot boundaries and optionally split long shots.

    :param file_path: Path to video media file.
    :param threshold: Adaptive ratio against neighboring frame changes.
    :param max_segment_dur: Optional maximum segment duration in seconds.
    :returns: Chronological video-relative start/end pairs in seconds.
    :raises ValueError: If either supplied limit is nonpositive.
    """
    if threshold <= 0:
        raise ValueError("Adaptive scene threshold must be positive.")
    if max_segment_dur is not None and max_segment_dur <= 0:
        raise ValueError("Maximum segment duration must be positive.")
    annotate_trace(
        detector="AdaptiveDetector", adaptive_threshold=threshold, window_width=2, min_content_val=15.0
    )

    from scenedetect import AdaptiveDetector, detect

    scenes = detect(
        file_path,
        AdaptiveDetector(
            adaptive_threshold=threshold,
            min_scene_len=1,
            window_width=2,
            min_content_val=15.0,
        ),
        start_in_scene=True,
    )

    segments: list[tuple[float, float]] = []
    for start, end in scenes:
        start_time = start.seconds if hasattr(start, "seconds") else start.get_seconds()
        end_time = end.seconds if hasattr(end, "seconds") else end.get_seconds()
        duration = end_time - start_time
        if duration <= 0:
            continue
        chunks = int(np.ceil(duration / max_segment_dur)) if max_segment_dur is not None else 1
        for index in range(chunks):
            chunk_start = start_time + duration * index / chunks
            chunk_end = end_time if index == chunks - 1 else start_time + duration * (index + 1) / chunks
            segments.append((float(chunk_start), float(chunk_end)))
    annotate_trace(scene_count=len(segments))
    return segments


@traced("video.extract_candidate_segments")
def extract_candidate_segments(
    file_path: str,
    asset_id: str = "video_01",
    target_segment_dur: Optional[float] = None,
) -> list[CandidateSegment]:
    """Extract shot candidates with motion and sharpness evidence.

    :param file_path: Path to video media file.
    :param asset_id: Asset identifier.
    :param target_segment_dur: Optional maximum candidate duration in seconds.
    :returns: Chronological candidates with bounds and motion peaks in video-relative seconds.
    """
    return _extract_candidates(file_path, asset_id, target_segment_dur)


def extract_source_analysis(
    file_path: str,
    asset_id: str = "video_01",
    target_segment_dur: Optional[float] = None,
) -> SourceAnalysis:
    """Extract candidate segments along with detailed source motion profiles.

    :param file_path: Path to video media file.
    :param asset_id: Asset identifier.
    :param target_segment_dur: Optional maximum candidate duration in seconds.
    :returns: SourceAnalysis container with candidates and profiles.
    """
    profiles: list[SourceMotionProfile] = []
    coverage: list[bool] = []
    candidates = _extract_candidates(file_path, asset_id, target_segment_dur, profiles, coverage)
    return SourceAnalysis(
        candidates,
        profiles,
        complete=bool(candidates) and all(coverage) and all(p.complete for p in profiles),
    )


def _probe_video_duration(file_path: str) -> Optional[float]:
    """Read video-stream duration only when decoder metadata disagrees with coverage."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=duration",
                "-of",
                "json",
                file_path,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        duration = float(json.loads(result.stdout)["streams"][0]["duration"])
        return duration if np.isfinite(duration) and duration > 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError):
        return None


def _extract_candidates(
    file_path: str,
    asset_id: str,
    target_segment_dur: Optional[float],
    profiles: Optional[list[SourceMotionProfile]] = None,
    coverage: Optional[list[bool]] = None,
) -> list[CandidateSegment]:
    """Decode candidate intervals and compute motion, sharpness, and peak times."""
    media_asset = extract_video_metadata(file_path, asset_id=asset_id)
    scene_intervals = detect_scene_changes(file_path, max_segment_dur=target_segment_dur)
    if coverage is not None:
        covered, complete = 0.0, bool(scene_intervals)
        tolerance = 1 / media_asset.fps
        for start, end in scene_intervals:
            if not np.isfinite([start, end]).all() or end <= start or abs(start - covered) > tolerance:
                complete = False
            covered = end
        duration_matches = abs(covered - media_asset.duration) <= tolerance + 1e-6
        if complete and not duration_matches:
            stream_duration = _probe_video_duration(file_path)
            duration_matches = (
                stream_duration is not None and abs(covered - stream_duration) <= tolerance + 1e-6
            )
            logger.info(
                "Source coverage %.6fs, decoder duration %.6fs, video-stream duration %s",
                covered,
                media_asset.duration,
                stream_duration,
            )
        coverage.append(complete and duration_matches)

    cap = cv2.VideoCapture(file_path)
    try:
        fps = media_asset.fps

        candidates: list[CandidateSegment] = []
        incomplete_scenes = 0

        for start_t, end_t in scene_intervals:
            if end_t - start_t < MIN_CANDIDATE_DURATION:
                continue
            start_frame = int(start_t * fps)
            end_frame = int(end_t * fps)

            if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != start_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            motion_scores = []
            frame_timestamps = []
            sharpness_scores = []
            prev_gray = None

            curr_f = start_frame
            while curr_f < end_frame:
                ret, frame = cap.read()
                if not ret:
                    break

                if (curr_f - start_frame) % 4 == 0:
                    gray = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        m_score = calculate_frame_motion(prev_gray, gray)
                        motion_scores.append(m_score)
                        frame_timestamps.append(float(curr_f / fps))
                    sharpness_scores.append(calculate_frame_sharpness(gray))
                    prev_gray = gray

                curr_f += 1

            if curr_f < end_frame:
                incomplete_scenes += 1
                logger.warning(
                    "Incomplete scene decode: %s | %.3f-%.3f | %d/%d frames",
                    os.path.basename(file_path),
                    start_t,
                    end_t,
                    curr_f - start_frame,
                    end_frame - start_frame,
                )

            avg_motion = float(np.mean(motion_scores)) if motion_scores else 0.5
            avg_sharpness = float(np.mean(sharpness_scores)) if sharpness_scores else 0.5

            if motion_scores and frame_timestamps:
                peak_idx = int(np.argmax(motion_scores))
                peak_time = frame_timestamps[peak_idx]
            else:
                peak_time = float((start_t + end_t) / 2.0)

            candidates.append(
                CandidateSegment(
                    asset_id=asset_id,
                    file_path=file_path,
                    source_start=float(start_t),
                    source_end=float(end_t),
                    motion_score=min(1.0, max(0.0, avg_motion)),
                    quality_score=min(1.0, max(0.0, avg_sharpness)),
                    peak_motion_time=peak_time,
                )
            )
            if profiles is not None:
                profiles.append(
                    SourceMotionProfile(
                        float(start_t),
                        float(end_t),
                        fps,
                        tuple(
                            MotionSample(time, score) for time, score in zip(frame_timestamps, motion_scores)
                        ),
                        complete=curr_f == end_frame,
                    )
                )
    finally:
        release_capture(cap)
    annotate_trace(candidate_count=len(candidates), incomplete_scenes=incomplete_scenes)
    return candidates
