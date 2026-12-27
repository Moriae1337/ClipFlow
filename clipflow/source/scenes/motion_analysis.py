"""Shared video metadata, motion and sharpness measurements for window indexing."""

from __future__ import annotations

import math
import os
import sys
from typing import NamedTuple

import cv2
import numpy as np

from clipflow.source.scenes.shot_bounds import OPTICAL_FLOW_BASE_SPEED, SHARPNESS_PROXY_SCALE_FACTOR


def release_capture(capture: cv2.VideoCapture) -> None:
    """Release once, preserving any exception already propagating to cleanup."""
    active_error = sys.exc_info()[0] is not None
    try:
        capture.release()
    except BaseException:
        if not active_error:
            raise


class VideoTiming(NamedTuple):
    """Duration in seconds and nominal frame rate of a video."""

    duration: float
    fps: float


def capture_rate(capture: cv2.VideoCapture) -> float:
    """Use the nominal rate or the scene decoder's 30 fps fallback for invalid metadata."""
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    return fps if math.isfinite(fps) and fps > 0 else 30.0


def read_video_timing(file_path: str) -> VideoTiming:
    """Read frame rate and duration with OpenCV; a missing frame rate counts as 30 fps.

    Raises:
        ValueError: If the video cannot be opened.
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Video file '{file_path}' not found.")

    capture = cv2.VideoCapture(file_path)
    try:
        if not capture.isOpened():
            raise ValueError(f"Failed to open video file '{file_path}'.")
        fps = capture_rate(capture)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        release_capture(capture)

    return VideoTiming(max(0.1, total_frames / fps), fps)


def calculate_frame_motion(prev_frame: np.ndarray, curr_frame: np.ndarray) -> float:
    """Score motion between grayscale frames by flow speed and direction spread."""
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
    direction = min(1.0, float(np.std(ang)) / 90.0)
    speed = min(1.0, float(np.mean(mag)) / OPTICAL_FLOW_BASE_SPEED)
    return min(1.0, max(0.0, speed * (0.5 + 0.5 * direction)))


def calculate_frame_sharpness(frame: np.ndarray) -> float:
    """Normalize Laplacian variance of a grayscale frame."""
    variance = float(cv2.Laplacian(frame, cv2.CV_64F).var())
    return min(1.0, variance / SHARPNESS_PROXY_SCALE_FACTOR)
