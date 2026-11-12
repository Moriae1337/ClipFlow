"""Shared video metadata, motion and sharpness measurements for window indexing."""

from __future__ import annotations

import logging
import os
import sys

import cv2
import numpy as np

from clipflow.contracts.media import MediaAsset
from clipflow.scenes.settings import (
    OPTICAL_FLOW_BASE_SPEED,
    SHARPNESS_PROXY_SCALE_FACTOR,
)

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
