"""Interpolate and enlarge frames with exported ONNX models, without PyTorch."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from clipflow.core.onnx_runtime import OnnxModel, memory_budget


def _run(model: OnnxModel, height: int, width: int, **inputs: np.ndarray) -> np.ndarray:
    """Run a model on pictures of the given size and return its first output."""
    return model.run(inputs, dict(height=height, width=width))[0]


class FilmInterpolator(ABC):
    """Interpolate in eighths using at most three FILM midpoint predictions."""

    @abstractmethod
    def predict(self, left: Any, right: Any) -> Any:
        """Predict the midpoint between two source frames."""

    def interpolate(self, left: Any, right: Any, alpha: float) -> Any:
        """Draw the picture at the nearest eighth of the way from left to right."""
        return self.interpolate_pair(left, right, alpha, {})

    def interpolate_pair(self, left: Any, right: Any, alpha: float, midpoints: dict[int, Any]) -> Any:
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


class RifeOnnx:
    """Predict any moment between two frames with RIFE 4.6."""

    def __init__(self, path: Path) -> None:
        self.model = OnnxModel(path)

    def interpolate(self, left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
        """Draw the BGR uint8 picture at the fraction `alpha` of the way from left to right."""
        height, width = left.shape[:2]
        down, across = (-height) % 32, (-width) % 32
        a, b = (cv2.copyMakeBorder(frame, 0, down, 0, across, cv2.BORDER_CONSTANT) for frame in (left, right))
        image = _run(self.model, *a.shape[:2], left=a, right=b, time=np.array([alpha], np.float32))
        return image[:height, :width].copy()


class FilmOnnx(FilmInterpolator):
    """Predict midpoints with FILM v1, reaching other moments by halving."""

    overlap = 192
    # Measured peaks per pixel: the compiled graph, then operation by operation.
    compiled, lean = 9600, 4300

    def __init__(self, path: Path) -> None:
        self.model = OnnxModel(path)

    def _run(self, a: np.ndarray, b: np.ndarray, budget: int) -> np.ndarray:
        """Run one tile, operation by operation when the compiled graph would not fit `budget` bytes."""
        height, width = a.shape[:2]
        return self.model.run(dict(left=a, right=b), dict(height=height, width=width),
                              lean=height * width * self.compiled > budget)[0]

    def _image(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Predict the padded frame whole, or blend overlapping tiles when it needs too much memory."""
        budget, tile = memory_budget(), list(a.shape[:2])
        while tile[0] * tile[1] * self.lean > budget and max(tile) > 512:
            longer = tile.index(max(tile))
            tile[longer] = -(-((tile[longer] + self.overlap) // 2) // 64) * 64
        if tuple(tile) == a.shape[:2]:
            return self._run(a, b, budget)
        total, weights = np.zeros(a.shape, np.float32), np.zeros((*a.shape[:2], 1), np.float32)
        ramps = [np.minimum(np.arange(side) + 1, self.overlap // 2) for side in tile]
        weight = np.outer(*(np.minimum(ramp, ramp[::-1]).astype(np.float32) for ramp in ramps))[..., None]
        for top, _, _ in spans(a.shape[0], tile[0], self.overlap // 2):
            for x, _, _ in spans(a.shape[1], tile[1], self.overlap // 2):
                area = slice(top, top + tile[0]), slice(x, x + tile[1])
                total[area] += weight * self._run(np.ascontiguousarray(a[area]), np.ascontiguousarray(b[area]), budget)
                weights[area] += weight
        return np.rint(total / weights).astype(np.uint8)

    def predict(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Predict the midpoint between two BGR uint8 pictures of any size."""
        height, width = left.shape[:2]
        down, across = (-height) % 64, (-width) % 64
        y, x = down // 2, across // 2
        a, b = (cv2.copyMakeBorder(frame, y, down - y, x, across - x, cv2.BORDER_CONSTANT) for frame in (left, right))
        return self._image(a, b)[y : y + height, x : x + width].copy()


class CompactOnnx:
    """Enlarge fixed-size tiles of single frames four times with a Real-ESRGAN compact model."""

    tile, margin = 368, 24

    def __init__(self, path: Path) -> None:
        self.model = OnnxModel(path)

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        """Enlarge N×H×W×3 uint8 BGR tiles four times."""
        return np.stack([_run(self.model, self.tile, self.tile, frame=np.ascontiguousarray(tile)) for tile in batch])


class RealBasicVsrOnnx:
    """Enlarge fixed-size tiles of consecutive frames four times, following `models_torch._VideoUpscaler`."""

    tile, margin = 224, 32
    stages = ("clean", "flow", "backward", "forward", "enlarge")

    def __init__(self, folder: Path) -> None:
        self.models = {name: OnnxModel(folder / f"realbasicvsr-{name}.onnx") for name in self.stages}

    def _stage(self, name: str, **inputs: np.ndarray) -> np.ndarray:
        return _run(self.models[name], self.tile, self.tile, **inputs)

    def _propagate(self, frames: list[np.ndarray], direction: str) -> list[np.ndarray]:
        """Carry features from frame to frame along the estimated motion."""
        features = np.zeros((1, 64, self.tile, self.tile), np.float16)
        still = np.zeros((1, 2, self.tile, self.tile), np.float32)
        result = []
        for i, frame in enumerate(frames):
            flow = self._stage("flow", target=frame, source=frames[i - 1]) if i else still
            features = self._stage(direction, frame=frame, features=features, flow=flow)
            result.append(features)
        return result

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        """Enlarge N×H×W×3 uint8 BGR tiles four times."""
        x = np.ascontiguousarray(batch[..., ::-1].transpose(0, 3, 1, 2)).astype(np.float32) / 255
        frames = [x[i : i + 1] for i in range(len(x))]
        for _ in range(3):
            residuals = [self._stage("clean", frame=frame) for frame in frames]
            frames = [frame + residual for frame, residual in zip(frames, residuals)]
            if np.mean([np.abs(residual).mean() for residual in residuals]) < 5 / 255:
                break
        backward = self._propagate(frames[::-1], "backward")[::-1]
        forward = self._propagate(frames, "forward")
        large = np.concatenate([self._stage("enlarge", backward=a, forward=b, frame=frame)
                                for a, b, frame in zip(backward, forward, frames)])
        return np.rint(large.clip(0, 1) * 255).astype(np.uint8).transpose(0, 2, 3, 1)[..., ::-1]


def files(key: str, folder: Path) -> list[Path]:
    """The files that the enlarging model `key` needs."""
    if key == "realbasicvsr":
        return [folder / f"realbasicvsr-{name}.onnx" for name in RealBasicVsrOnnx.stages]
    return [folder / f"{key}.onnx"]


def upscaler(key: str, folder: Path) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """Open an enlarging model, or return `None` when a file is missing."""
    if not all(path.is_file() for path in files(key, folder)):
        return None
    return RealBasicVsrOnnx(folder) if key == "realbasicvsr" else CompactOnnx(folder / f"{key}.onnx")


def spans(length: int, tile: int, margin: int) -> list[tuple[int, int, int]]:
    """Cover a side with equal tiles whose edges, `margin` wide, are discarded inside the frame.

    Returns:
        For each tile its start and the first and last kept positions. A side shorter than a tile gets one tile.
    """
    if length <= tile:
        return [(0, 0, length)]
    count = -(-(length - 2 * margin) // (tile - 2 * margin))
    starts = [round(i * (length - tile) / (count - 1)) for i in range(count)]
    joins = [0, *((a + tile + b) // 2 for a, b in zip(starts, starts[1:])), length]
    return list(zip(starts, joins, joins[1:]))
