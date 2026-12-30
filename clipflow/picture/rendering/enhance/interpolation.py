"""Choose, own and run frame interpolation on a source PTS interval."""

import os
from abc import ABC, abstractmethod
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Optional, Protocol

from clipflow.core.contracts.time_map import FrameSelection
from clipflow.core.onnx_runtime import prefer_pytorch
from clipflow.core.paths import model_directory
from clipflow.picture.rendering.frame_decoder import DecodedFrame

if TYPE_CHECKING:
    import numpy as np

CHANGED_PIXEL_LEVELS = 8  # A pixel changed when one of its channels differs by more than this.
REPEAT_SIZE = (320, 180)


def looks_repeated(anchor: "np.ndarray", frame: "np.ndarray") -> bool:
    """Compare a frame against the start of its run to limit accumulated drift."""
    import cv2
    import numpy as np

    if (
        anchor.shape != frame.shape
        or anchor.ndim != 3
        or anchor.shape[2] != 3
        or not anchor.size
        or anchor.dtype != np.uint8
        or frame.dtype != np.uint8
    ):
        raise ValueError("Expected matching nonempty uint8 BGR frames.")

    diff = cv2.absdiff(anchor, frame)
    if diff.mean() > 0.5 or (diff.max(axis=2) > CHANGED_PIXEL_LEVELS).mean() > 0.001:
        return False
    # Slide the window so small changes across block boundaries stay together.
    blocks = cv2.boxFilter(diff, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_CONSTANT)
    return float(np.max(blocks)) <= 2.0


@dataclass(frozen=True)
class InterpolationDecision:
    """Keep the selected source frames alongside the requested action."""

    action: Literal["original", "interpolate", "repeat", "cut", "native"]
    frame: FrameSelection


def decide_interpolation(
    frame: FrameSelection,
    *,
    enabled: bool,
    scene_cut: bool = False,
    repeated: bool = False,
) -> InterpolationDecision:
    """Choose how to produce a requested output frame.

    Args:
        scene_cut: A cut separates the two selected source frames.
        repeated: The pair is a confirmed repeat, excluding review candidates.
    """
    action: Literal["original", "interpolate", "repeat", "cut", "native"]
    if frame.left == frame.right:
        action = "original"
    elif scene_cut:
        action = "cut"
    elif not enabled:
        action = "native"
    elif repeated:
        action = "repeat"
    else:
        action = "interpolate"

    return InterpolationDecision(action, frame)


def choose_backend(mode: str, alpha: float, *, rife_available: bool = True) -> str:
    """Choose an eligible model after cut and repeat checks."""
    if mode == "auto":
        if alpha < 0.125:
            return "native"
        return "rife" if rife_available else "film"
    return mode


def candidate_issue(left, right, image, alpha: float) -> Optional[str]:
    """Flag gross unsupported edges or a near-exact double exposure on BGR thumbnails."""
    import cv2
    import numpy as np

    a, b, c = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (left, right, image))
    low, high = cv2.min(a, b), cv2.max(a, b)
    # Allow small displacements and subpixel filtering around existing contours.
    kernel = np.ones((5, 5), np.uint8)
    outside = cv2.max(cv2.subtract(cv2.erode(low, kernel), c),
                      cv2.subtract(c, cv2.dilate(high, kernel)))
    unsupported = outside > 48
    share = unsupported.mean()
    if share > 0.05:
        return "warp"

    moving = cv2.absdiff(a, b) > 48
    if 0.2 <= alpha <= 0.8 and (moving_count := moving.sum()) >= 128:
        blend = cv2.addWeighted(a, 1 - alpha, b, alpha, 0)
        matched = moving & (cv2.absdiff(c, blend) < 4)
        matched_count = matched.sum()
        if matched_count > 0.9 * moving_count:
            return "ghost"
        if matched_count >= 128:
            def count(mask):
                return cv2.boxFilter(mask.astype(np.uint8), cv2.CV_32S, (32, 32),
                                     normalize=False, borderType=cv2.BORDER_CONSTANT)

            hits = count(matched)
            if np.any((hits >= 128) & (hits > 0.95 * count(moving))):
                return "ghost"

    # A local anomaly does not justify replacing the entire frame.
    if share > 0.002:
        excess = unsupported.astype(np.float32) - moving.astype(np.float32) * 0.5
        if cv2.blur(excess, (32, 32), borderType=cv2.BORDER_CONSTANT).max() > 0.5:
            return "local_warp"
    return None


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


class FilmInterpolator(ABC):
    """Interpolate in eighths using at most three FILM midpoint predictions."""

    @abstractmethod
    def predict(self, left, right):
        """Predict the midpoint between two source frames."""

    def interpolate(self, left, right, alpha: float):
        return self.interpolate_pair(left, right, alpha, {})

    def interpolate_pair(self, left, right, alpha: float, midpoints: dict):
        """Reuse the three internal nodes of one source pair's subdivision tree."""
        index = round(alpha * 8)
        lo, hi = 0, 8
        while lo < index < hi:
            mid = (lo + hi) // 2
            if mid in midpoints:
                image = midpoints[mid]
            else:
                image = self.predict(left, right)
                if mid % 2 == 0:
                    midpoints[mid] = image
            if index == mid:
                return image
            if index < mid:
                right, hi = image, mid
            else:
                left, lo = image, mid
        return left if index == lo else right


def weights_file(name: str) -> Path:
    root = model_directory(os.environ.get("CLIPFLOW_VFI_DIR"), Path(".clipflow-models/interpolation"))
    return root / {"rife": "rife46.bin", "film": "film.npz"}[name]


def onnx_file(name: str) -> Path:
    return weights_file(name).with_name({"rife": "rife46.onnx", "film": "film.onnx"}[name])


def installed(name: str) -> bool:
    """Whether `rife` or `film` can run from a PyTorch or an ONNX file."""
    return onnx_file(name).is_file() or weights_file(name).is_file()


def _load(name: str) -> FrameInterpolator:
    """Load separately installed local models without downloading assets."""
    exported = onnx_file(name)
    path = weights_file(name)
    if exported.is_file() and not prefer_pytorch(path):
        from clipflow.picture.rendering.enhance.onnx_picture import FilmOnnx, RifeOnnx

        return (FilmOnnx if name == "film" else RifeOnnx)(exported)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} weights at {path}. Configure CLIPFLOW_VFI_DIR.")
    try:
        import torch

        from clipflow.picture.rendering.enhance.interpolation_models import Film, Rife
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
        self.rife_available = installed("rife")
        self.unavailable = None if self.rife_available or installed("film") else "missing_weights"

    def begin_clip(self, index: int, first: int) -> None:
        """Reset local diagnostics on the exact output frame grid."""
        self.pair = None
        self.midpoints.clear()
        if self.review is not None:
            self.clip = self.review.setdefault(index, {})
            self.clip.update(first=first, frames=0, duplicates=0, decisions=Counter(), issues=Counter(), samples=[])
            self.previous: Optional[float] = None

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

    def _load(self, backend: str, mode: str) -> bool:
        """Load a model once. In auto mode, record why it is unavailable and return False."""
        if backend in self.models:
            return True
        if mode == "auto" and self.unavailable:
            self.record(self.unavailable)
            return False
        try:
            self.models[backend] = _model(backend)
        except MissingInterpolationDependency:
            if mode != "auto":
                raise
            self.unavailable = "missing_dependency"
            self.record(self.unavailable)
            return False
        return True

    def _infer(self, backend: str, left: DecodedFrame, right: DecodedFrame, a, b, alpha: float):
        """Return the interpolated BGR image and record how many inferences it took."""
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
        self.record("inference_calls", calls)
        return image

    def _note_issue(self, issue: str, target: float, replaced: bool) -> None:
        if self.clip is None:
            return
        self.clip["issues"][issue] += 1
        if len(self.clip["samples"]) < 12:
            self.clip["samples"].append(dict(issue=issue, frame=self.clip["first"] + self.clip["frames"],
                                             source=round(target, 6), replaced=replaced))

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
        import av
        import cv2


        alpha = (target - left.timestamp) / (right.timestamp - left.timestamp)
        a, b = (item.frame.to_ndarray(format="bgr24") for item in (left, right))
        small_a, small_b = (cv2.resize(image, REPEAT_SIZE, interpolation=cv2.INTER_AREA) for image in (a, b))
        difference = float(cv2.absdiff(small_a, small_b).mean())
        decision = decide_interpolation(
            FrameSelection(0, 1, alpha),
            enabled=True,
            scene_cut=difference > 45,
            repeated=looks_repeated(small_a, small_b),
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
        if not self._load(backend, mode):
            return left
        image = self._infer(backend, left, right, a, b, alpha)
        issue = candidate_issue(small_a, small_b, cv2.resize(image, REPEAT_SIZE, interpolation=cv2.INTER_AREA), alpha)
        if issue:
            replace = mode == "auto" and issue == "warp"
            self._note_issue(issue, target, replace)
            if replace:
                self.record("quality_hold")
                return left
        self.record(backend)
        return DecodedFrame(target, av.VideoFrame.from_ndarray(image, format="bgr24"))
