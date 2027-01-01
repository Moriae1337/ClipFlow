"""Choose, own and run frame interpolation on a source PTS interval."""

import os
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Protocol

import av
import cv2
import numpy as np

from clipflow.core.onnx_runtime import prefer_pytorch
from clipflow.core.paths import model_directory
from clipflow.picture.rendering.frame_decoder import DecodedFrame

_CHANGED_LEVELS = 8  # A pixel changed when one of its channels differs by more than this.
_THUMBNAIL = (320, 180)


def looks_repeated(anchor: np.ndarray, frame: np.ndarray) -> bool:
    """Compare a frame against the start of its run to limit accumulated drift."""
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
    if diff.mean() > 0.5 or (diff.max(axis=2) > _CHANGED_LEVELS).mean() > 0.001:
        return False
    # Slide the window so small changes across block boundaries stay together.
    blocks = cv2.boxFilter(diff, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_CONSTANT)
    return float(np.max(blocks)) <= 2.0


def _issue(left: np.ndarray, right: np.ndarray, image: np.ndarray, alpha: float) -> Optional[str]:
    """Flag gross unsupported edges or a near-exact double exposure on BGR thumbnails."""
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
            def count(mask: np.ndarray) -> np.ndarray:
                return cv2.boxFilter(mask.astype(np.uint8), cv2.CV_32S, (32, 32),
                                     normalize=False, borderType=cv2.BORDER_CONSTANT)

            hits = count(matched)
            if np.any((hits >= 128) & (hits > 0.95 * count(moving))):
                return "ghost"

    # A local anomaly does not justify replacing the entire frame.
    if share > 0.002:
        excess = unsupported.astype(np.float32) - moving.astype(np.float32) * 0.5
        if np.max(cv2.blur(excess, (32, 32), borderType=cv2.BORDER_CONSTANT)) > 0.5:
            return "local_warp"
    return None


class MissingInterpolationDependency(RuntimeError):
    """An optional inference dependency is unavailable."""


class FrameInterpolator(Protocol):
    """Predict an intermediate BGR uint8 frame from matching source arrays."""

    def interpolate(self, left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
        """Draw the picture at the fraction `alpha` of the way from left to right."""
        ...


def weights_file(name: str) -> Path:
    """Return where the PyTorch weights of `rife` or `film` belong."""
    root = model_directory(os.environ.get("CLIPFLOW_VFI_DIR"), Path(".clipflow-models/interpolation"))
    return root / {"rife": "rife46.bin", "film": "film.npz"}[name]


def onnx_file(name: str) -> Path:
    """Return where the exported model of `rife` or `film` belongs."""
    return weights_file(name).with_name({"rife": "rife46.onnx", "film": "film.onnx"}[name])


def installed(name: str) -> bool:
    """Whether `rife` or `film` can run from a PyTorch or an ONNX file."""
    return onnx_file(name).is_file() or weights_file(name).is_file()


def _load(name: str) -> FrameInterpolator:
    """Load separately installed local models without downloading assets."""
    exported = onnx_file(name)
    path = weights_file(name)
    if exported.is_file() and not prefer_pytorch(path):
        from clipflow.picture.rendering.enhance.models_onnx import FilmOnnx, RifeOnnx

        return (FilmOnnx if name == "film" else RifeOnnx)(exported)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} weights at {path}. Configure CLIPFLOW_VFI_DIR.")
    try:
        import torch

        from clipflow.picture.rendering.enhance.models_torch import Film, Rife
    except ImportError as exc:
        raise MissingInterpolationDependency("Install clipflow[interpolation] for neural interpolation.") from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return (Film if name == "film" else Rife)(path, device)


class InterpolationSession:
    """Reuse model weights across shots, with no cross-shot frame history.

    Attributes:
        counts: How many output frames got each decision, over all clips.
        clips: Decisions, suspected distortions and their samples by clip index.
    """

    def __init__(self) -> None:
        self.models: dict[str, FrameInterpolator] = {}
        self.counts: Counter[str] = Counter()
        self.clips: dict[int, dict[str, Any]] = {}
        self.clip: Optional[dict[str, Any]] = None
        self.previous: Optional[float] = None
        self.pair: Optional[tuple[DecodedFrame, DecodedFrame]] = None
        self.midpoints: dict[int, np.ndarray] = {}
        self.rife_available = installed("rife")
        self.unavailable = None if self.rife_available or installed("film") else "missing_weights"

    def begin_clip(self, index: int, first: int) -> None:
        """Start the diagnostics of one clip whose first output frame is `first`."""
        self.pair = self.previous = None
        self.midpoints.clear()
        self.clip = self.clips[index] = dict(first=first, frames=0, duplicates=0, decisions=Counter(),
                                             issues=Counter(), samples=[])

    def observe(self, result: DecodedFrame) -> DecodedFrame:
        """Count reused source timestamps separately from visually repeated pairs."""
        if self.clip is not None:
            self.clip["duplicates"] += int(self.previous == result.timestamp)
            self.previous = result.timestamp
            self.clip["frames"] += 1
        return result

    def _record(self, action: str, count: int = 1) -> None:
        if self.clip is not None:
            self.clip["decisions"][action] += count
        self.counts[action] += count

    def _load(self, backend: str, mode: str) -> bool:
        """Load a model once. In auto mode, record why it is unavailable and return False."""
        if backend in self.models:
            return True
        if mode == "auto" and self.unavailable:
            self._record(self.unavailable)
            return False
        try:
            self.models[backend] = _load(backend)
        except MissingInterpolationDependency:
            if mode != "auto":
                raise
            self.unavailable = "missing_dependency"
            self._record(self.unavailable)
            return False
        return True

    def _infer(self, backend: str, left: DecodedFrame, right: DecodedFrame, a: np.ndarray, b: np.ndarray,
               alpha: float) -> np.ndarray:
        """Return the interpolated BGR image and record how many inferences it took."""
        model: Any = self.models[backend]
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
        self._record("inference_calls", calls)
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
        """Return the picture at source second `target`, an original frame or one drawn between two of them.

        Source timing stays intact, and pictures never blend across a cut or the clip's half-open bounds.

        Args:
            mode: `off`, `rife`, `film` or `auto`, which also holds a frame when the drawn one looks broken.
            start: First source second of the clip. `end` is the first one after it.
        """
        if mode == "off" or right is None or target <= left.timestamp + 1e-9:
            self._record("original")
            return left
        if left.timestamp < start or right.timestamp >= end:
            self._record("boundary")
            # Rounded source in-points can leave the previous shot just before the first kept PTS.
            if left.timestamp < start <= right.timestamp < end:
                if right.timestamp - target < target - left.timestamp:
                    return right
            return left
        alpha = (target - left.timestamp) / (right.timestamp - left.timestamp)
        a, b = (item.frame.to_ndarray(format="bgr24") for item in (left, right))
        small_a, small_b = (cv2.resize(image, _THUMBNAIL, interpolation=cv2.INTER_AREA) for image in (a, b))
        difference = float(cv2.absdiff(small_a, small_b).mean())
        if difference > 45:
            self._record("cut")
            return left
        if looks_repeated(small_a, small_b):
            self._record("repeat")
            return left
        backend = mode
        if mode == "auto":
            if alpha < 0.125:
                self._record("native")
                return left
            backend = "rife" if self.rife_available else "film"
        if backend == "film" and round(alpha * 8) in (0, 8):
            self._record("film_endpoint")
            return left if alpha < 0.5 else right
        if not self._load(backend, mode):
            return left
        image = self._infer(backend, left, right, a, b, alpha)
        issue = _issue(small_a, small_b, cv2.resize(image, _THUMBNAIL, interpolation=cv2.INTER_AREA), alpha)
        if issue:
            replace = mode == "auto" and issue == "warp"
            self._note_issue(issue, target, replace)
            if replace:
                self._record("quality_hold")
                return left
        self._record(backend)
        return DecodedFrame(target, av.VideoFrame.from_ndarray(image, format="bgr24"))
