"""Per-render model ownership and guarded synthesis on a source PTS interval."""

import os
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Optional, Protocol

from clipflow.contracts.time_map import FrameSelection
from clipflow.infrastructure.model_paths import model_directory
from clipflow.rendering.frame_decoder import DecodedFrame
from clipflow.rendering.interpolation_policy import candidate_issue, choose_backend, decide_interpolation

_report: ContextVar[Optional[Counter]] = ContextVar("interpolation_report", default=None)


_review: ContextVar[Optional[dict]] = ContextVar("motion_review", default=None)


@contextmanager
def interpolation_report(review=None):
    """Collect per-output decisions without sharing counters between renders."""
    counts = Counter()
    token = _report.set(counts)
    review_token = _review.set(review)
    try:
        yield counts
    finally:
        _report.reset(token)
        _review.reset(review_token)


class MissingInterpolationDependency(RuntimeError):
    """An optional inference dependency is unavailable."""


class FrameInterpolator(Protocol):
    """Predict an intermediate BGR uint8 frame from matching source arrays."""

    def interpolate(self, left, right, alpha: float): ...


def _weights(name: str) -> Path:
    root = model_directory(os.environ.get("CLIPFLOW_VFI_DIR"), Path(".clipflow-models/interpolation"))
    return root / {"rife": "rife46.bin", "film": "film.npz"}[name]


def _load(name: str) -> FrameInterpolator:
    """Load separately installed local models without downloading assets."""
    path = _weights(name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} weights at {path}. Configure CLIPFLOW_VFI_DIR.")
    try:
        import torch

        from clipflow.rendering.interpolation_models import Film, Rife
    except ImportError as exc:
        raise MissingInterpolationDependency("Install clipflow[interpolation] for neural interpolation.") from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return (Film if name == "film" else Rife)(path, device)


_project_models = ContextVar("project_interpolation_models", default=None)


@contextmanager
def project_models():
    """Reuse weights only while rendering consecutive clips in one project."""
    token = _project_models.set({})
    try:
        yield
    finally:
        _project_models.reset(token)


def _model(name):
    models = _project_models.get()
    if models is None:
        return _load(name)
    if name not in models:
        models[name] = _load(name)
    return models[name]


class InterpolationSession:
    """Reuse model weights across shots, with no cross-shot frame history."""

    def __init__(self):
        self.models: dict[str, FrameInterpolator] = {}
        self.counts = _report.get()
        self.review = _review.get()
        self.clip = None
        self.pair = None
        self.midpoints = {}
        self.rife_available = _weights("rife").is_file()
        self.unavailable = None if self.rife_available or _weights("film").is_file() else "missing_weights"

    def begin_clip(self, index: int, first: int) -> None:
        """Reset local diagnostics on the exact output frame grid."""
        self.pair = None
        self.midpoints.clear()
        if self.review is not None:
            self.clip = self.review.setdefault(index, {})
            self.clip.update(first=first, frames=0, duplicates=0, decisions=Counter(), issues=Counter(), samples=[])
            self.previous = None

    def observe(self, result: DecodedFrame) -> DecodedFrame:
        """Count reused source timestamps separately from visually repeated pairs."""
        if self.clip is not None:
            self.clip["duplicates"] += int(self.previous == result.timestamp)
            if "target" in self.clip:
                distance = abs(result.timestamp - self.clip["target"]["source_event"])
                if distance < self.clip.get("distance", float("inf")):
                    self.clip.update(distance=distance, closest_frame=self.clip["first"] + self.clip["frames"])
            self.previous = result.timestamp
            self.clip["frames"] += 1
        return result

    def record(self, action: str, count: int = 1) -> None:
        if self.clip is not None:
            self.clip["decisions"][action] += count
        if self.counts is not None:
            self.counts[action] += count

    def select(
        self,
        mode: str,
        left: DecodedFrame,
        right: Optional[DecodedFrame],
        target: float,
        start: float,
        end: float,
    ) -> DecodedFrame:
        """Keep source timing intact and never blend across the clip's half-open bounds."""
        if mode == "off" or right is None or target <= left.timestamp + 1e-9:
            self.record("original")
            return left
        if left.timestamp < start or right.timestamp >= end:
            self.record("boundary")
            # Rounded source in-points can leave the previous shot just before the first kept PTS.
            if left.timestamp < start <= right.timestamp < end:
                if right.timestamp - target < target - left.timestamp:
                    return right
            return left
        import cv2

        from clipflow.scenes.refinement.repeated_frames import SIZE, looks_repeated

        alpha = (target - left.timestamp) / (right.timestamp - left.timestamp)
        a, b = (item.frame.to_ndarray(format="bgr24") for item in (left, right))
        x, y = (cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA) for image in (a, b))
        difference = float(cv2.absdiff(x, y).mean())
        decision = decide_interpolation(
            FrameSelection(0, 1, alpha),
            enabled=True,
            scene_cut=difference > 45,
            repeated=looks_repeated(x, y),
        )
        if decision.action != "interpolate":
            self.record(decision.action)
            return left
        backend = choose_backend(mode, alpha, rife_available=self.rife_available)
        if backend == "native":
            self.record("native")
            return left
        if backend == "film" and round(alpha * 8) in (0, 8):
            self.record("film_endpoint")
            return left if alpha < 0.5 else right
        if backend not in self.models:
            if mode == "auto" and self.unavailable:
                self.record(self.unavailable)
                return left
            try:
                self.models[backend] = _model(backend)
            except MissingInterpolationDependency:
                if mode != "auto":
                    raise
                self.unavailable = "missing_dependency"
                self.record(self.unavailable)
                return left
        model = self.models[backend]
        calls = 1
        if backend == "film" and hasattr(model, "interpolate_pair"):
            if self.pair is None or self.pair[0] is not left or self.pair[1] is not right:
                self.pair = left, right
                self.midpoints.clear()
            before = len(self.midpoints)
            image = model.interpolate_pair(a, b, alpha, self.midpoints)
            # Odd eighths are leaves and are never cached.
            calls = len(self.midpoints) - before + round(alpha * 8) % 2
        else:
            image = model.interpolate(a, b, alpha)
        if image.shape != a.shape or image.dtype != a.dtype:
            raise ValueError("Invalid interpolated image layout.")
        import av

        self.record("inference_calls", calls)
        issue = candidate_issue(x, y, cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA), alpha)
        if issue:
            replace = mode == "auto" and issue == "warp"
            if self.clip is not None:
                self.clip["issues"][issue] += 1
                if len(self.clip["samples"]) < 12:
                    self.clip["samples"].append(dict(issue=issue, frame=self.clip["first"] + self.clip["frames"],
                                                     source=round(target, 6), replaced=replace))
            if replace:
                self.record("quality_hold")
                return left
        self.record(backend)
        return DecodedFrame(target, av.VideoFrame.from_ndarray(image, format="bgr24"))
