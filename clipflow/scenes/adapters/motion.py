"""Optical-flow evidence collected during sequential source decoding."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from clipflow.scenes.models import WindowMotionProfile


class MotionProfileBuilder:
    """Collect small optical-flow proxies during an existing sequential decode."""

    def __init__(self, sample_fps: float = 15.0) -> None:
        if not np.isfinite(sample_fps) or sample_fps <= 0:
            raise ValueError("Motion sampling frequency must be positive and finite.")
        self.interval = 1.0 / sample_fps
        self._last_time: Optional[float] = None
        self._previous: Optional[np.ndarray] = None
        self._samples: list[tuple[float, np.ndarray, float, float]] = []

    def add(self, timestamp: float, gray: np.ndarray) -> None:
        """Accumulate motion evidence from sequential grayscale frames.

        :param timestamp: Increasing video-relative time in seconds.
        :param gray: Grayscale frame proxy.
        :raises ValueError: If optical flow contains nonfinite values.
        """
        if self._last_time is not None and timestamp - self._last_time < self.interval - 1e-6:
            return
        if self._previous is not None:
            flow = cv2.calcOpticalFlowFarneback(
                self._previous,
                gray,
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0,  # type: ignore[call-overload]
            )
            magnitude, angles = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            if not np.isfinite(magnitude).all() or not np.isfinite(angles).all():
                raise ValueError("Optical flow produced nonfinite values.")
            # Use pixels/second so mixed source frame rates have comparable units.
            assert self._last_time is not None
            magnitude = magnitude / (timestamp - self._last_time)
            histogram = (
                np.histogram(angles, bins=np.linspace(0, 2 * np.pi, 13), weights=magnitude)[0] / gray.size
            )
            self._samples.append(
                (
                    timestamp,
                    histogram,
                    float(magnitude.mean()),
                    float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                )
            )
        self._last_time = timestamp
        self._previous = gray

    def build(self) -> WindowMotionProfile:
        """Return accumulated samples with evidence arrays aligned by index."""
        return WindowMotionProfile(
            times=np.asarray([row[0] for row in self._samples]),
            histograms=np.asarray([row[1] for row in self._samples]).reshape(-1, 12),
            activity=np.asarray([row[2] for row in self._samples]),
            sharpness=np.asarray([row[3] for row in self._samples]),
        )
