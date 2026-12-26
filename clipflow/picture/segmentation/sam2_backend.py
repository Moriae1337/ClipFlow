"""Load local SAM 2.1 predictors and segment individual frames."""

import os
from collections.abc import Callable, Iterator
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Optional

import numpy as np

from clipflow.core.hardware import MODEL_BUILD
from clipflow.core.onnx_runtime import prefer_pytorch
from clipflow.core.paths import model_directory


class SamVideoTracker:
    """Reuse the video predictor while keeping each shot's memory separate."""

    def __init__(self, model: str = "balanced"):
        folder = active_onnx_folder(model)
        self.exported = folder is not None
        if folder is not None:
            from clipflow.picture.segmentation.sam2_onnx import SamOnnx, VideoTracker

            self.predictor: Any = VideoTracker(SamOnnx(folder))
        else:
            self.predictor = build_video_predictor(model)

    def track(
        self, video_path: str, initial_mask: np.ndarray, *, start_frame: int = 0
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Track from one selected frame and yield uint8 masks in playback order.

        Args:
            video_path: One shot in SAM input format, such as a directory of numbered JPEGs.
            initial_mask: Nonempty 2D boolean or uint8 mask. Nonzero pixels are foreground.
            start_frame: Zero-based seed index within the shot. Earlier masks are buffered in RAM.

        Raises:
            RuntimeError: If SAM skips, repeats or misaligns frames.
        """
        yield from self._track(video_path, initial_mask, start_frame, include_prefix=True)

    def _track(
        self, video_path: str, initial_mask: np.ndarray, start_frame: int, *, include_prefix: bool
    ) -> Iterator[tuple[int, np.ndarray]]:
        if (
            not isinstance(initial_mask, np.ndarray)
            or initial_mask.ndim != 2
            or initial_mask.dtype not in (np.bool_, np.uint8)
            or not initial_mask.any()
        ):
            raise ValueError("Expected a nonempty 2D boolean or uint8 foreground mask.")
        if type(start_frame) is not int or start_frame < 0:
            raise ValueError("Expected a nonnegative integer start_frame.")

        seed = initial_mask > 0
        if self.exported:
            frames = sorted(path for path in Path(video_path).iterdir() if path.suffix.lower() in (".jpg", ".jpeg"))
            passes = partial(self.predictor.propagate, frames, seed)
            yield from self._merge(passes, len(frames), start_frame, include_prefix)
            return
        state = self.predictor.init_state(video_path=video_path, offload_video_to_cpu=True)
        try:
            if seed.shape != (state["video_height"], state["video_width"]):
                raise ValueError("Initial mask must match the shot resolution.")
            count = state["num_frames"]
            if start_frame < count:
                self.predictor.add_new_mask(inference_state=state, frame_idx=start_frame, obj_id=1, mask=seed)
            yield from self._merge(partial(self._propagate, state, seed), count, start_frame, include_prefix)
        finally:
            self.predictor.reset_state(state)

    @staticmethod
    def _merge(
        passes: Callable[[range], Iterator[tuple[int, np.ndarray]]], count: int, start_frame: int, include_prefix: bool
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Join the backward and forward passes in playback order."""
        if count < 1:
            raise ValueError("Expected at least one frame.")
        if start_frame >= count:
            raise ValueError("start_frame outside shot.")
        if include_prefix and start_frame:
            backward = list(passes(range(start_frame, -1, -1)))
            # Both passes include the seed. Only the last-frame case needs it from this pass.
            while len(backward) > 1:
                yield backward.pop()
            if start_frame == count - 1:
                yield backward.pop()
                return
            backward.clear()
        yield from passes(range(start_frame, count))

    def _propagate(self, state: dict, seed: np.ndarray, order: range) -> Iterator[tuple[int, np.ndarray]]:
        """Validate one inclusive SAM pass before merging the two directions."""
        predictions = self.predictor.propagate_in_video(
            state, start_frame_idx=order.start, reverse=order.step < 0
        )
        received = 0
        for index, _, masks in predictions:
            if received >= len(order) or index != order[received]:
                raise RuntimeError(f"Unexpected SAM frame {index} at position {received}.")
            if masks.shape != (1, 1, *seed.shape):
                raise RuntimeError(f"Invalid SAM mask dimensions at frame {index}.")
            if index == order.start:
                # SAM resamples its seed internally. Keep the user's original contour.
                mask = seed.astype(np.uint8) * 255
            else:
                mask = (masks[0, 0] > 0).byte().cpu().numpy()
                mask *= 255
            received += 1
            yield index, mask
        if received != len(order):
            raise RuntimeError(f"SAM returned {received} of {len(order)} frames.")


Points = tuple[tuple[float, float], ...]

MODELS = {
    "tiny": ("sam2.1_hiera_t.yaml", "tiny.pt"),
    "base_plus": ("sam2.1_hiera_b+.yaml", "base_plus.pt"),
}

PRESETS = {
    "fast": ("tiny", 512),
    "balanced": ("tiny", 1024),
    "quality": ("base_plus", 1024),
}


def _preset(model: str) -> tuple[str, int]:
    if model in PRESETS:
        return PRESETS[model]
    if model in MODELS:
        return model, 1024
    raise ValueError(f"Unknown SAM model: {model}")


def onnx_folder(model: str) -> Optional[Path]:
    """The folder of an exported model such as `onnx_tiny_1024`, or `None` when it is absent or incomplete."""
    from clipflow.picture.segmentation.sam2_onnx import complete

    name, resolution = _preset(model)
    root = model_directory(os.environ.get("CLIPFLOW_SAM_DIR"), Path(".clipflow-models/segmentation"))
    folder = root / f"onnx_{name}_{resolution}"
    return folder if complete(folder) else None


def active_onnx_folder(model: str) -> Optional[Path]:
    """The exported model to run, or `None` when PyTorch runs instead."""
    folder = onnx_folder(model)
    if folder is None:
        return None
    weights = folder.parent / MODELS[_preset(model)[0]][1]
    return None if find_spec("sam2") and prefer_pytorch(weights) else folder


def resolve_model(model: str) -> tuple[str, Path, str, list[str]]:
    """Resolve a shared image or video configuration without downloading weights."""
    name, resolution = _preset(model)
    config, filename = MODELS[name]
    root = model_directory(os.environ.get("CLIPFLOW_SAM_DIR"), Path(".clipflow-models/segmentation"))
    weights = root / filename
    if not weights.is_file():
        raise FileNotFoundError(f"Missing SAM weights: {weights}")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("SAM 2.1 dependencies are unavailable.") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    overrides = []
    if resolution == 512:
        overrides = [
            "++model.image_size=512",
            "++model.memory_attention.layer.self_attention.feat_sizes=[32,32]",
            "++model.memory_attention.layer.cross_attention.feat_sizes=[32,32]",
        ]
    return f"configs/sam2.1/{config}", weights, device, overrides


def build_video_predictor(model: str):
    """Build a forward tracker using the same local checkpoints as image segmentation."""
    config, weights, device, overrides = resolve_model(model)
    try:
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as exc:
        raise RuntimeError("SAM 2.1 dependencies are unavailable.") from exc

    with MODEL_BUILD:
        return build_sam2_video_predictor(
            config, str(weights), device=device, hydra_overrides_extra=overrides, apply_postprocessing=False
        )


def select_mask(masks, scores, box, positive=(), negative=()):
    """Prefer nonempty predictions satisfying prompts, then balance confidence and box spill."""
    left, top = np.floor(box[:2]).astype(int)
    right, bottom = np.ceil(box[2:]).astype(int)
    ranked = []
    for i, (mask, confidence) in enumerate(zip(masks, scores)):
        area = np.count_nonzero(mask)
        if not area or not np.isfinite(confidence):
            continue
        misses = sum(not mask[int(y), int(x)] for x, y in positive)
        misses += sum(bool(mask[int(y), int(x)]) for x, y in negative)
        spill = 1 - np.count_nonzero(mask[top:bottom, left:right]) / area
        # For sparse subjects a small boundary shift can erase a thin feature.
        # Keep an already well-contained, prompt-consistent seed in that case.
        if i == 0 and not misses and spill < 0.02 and area < 0.35 * (right - left) * (bottom - top):
            return 0
        ranked.append((misses, 0.5 * spill - float(confidence), i))
    if not ranked:
        raise ValueError("No usable mask. Revise the box or points.")
    return min(ranked)[2]


class SamSegmenter:
    """Generate foreground masks using local SAM 2.1 weights."""

    def __init__(self, model: str = "balanced"):
        self._box: Optional[np.ndarray] = None
        self._size: Optional[tuple[int, int]] = None
        self._ranked = False
        self.model_name, self.resolution = _preset(model)
        folder = active_onnx_folder(model)
        if folder is not None:
            from clipflow.picture.segmentation.sam2_onnx import ImagePredictor, SamOnnx

            self.device = "onnx"
            self.predictor: Any = ImagePredictor(SamOnnx(folder))
            return
        config, weights, self.device, overrides = resolve_model(model)
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError("SAM 2.1 dependencies are unavailable.") from exc

        with MODEL_BUILD:
            network = build_sam2(
                config, str(weights), device=self.device, hydra_overrides_extra=overrides, apply_postprocessing=False
            )
        self.predictor = SAM2ImagePredictor(network)
        if self.resolution == 512:
            # SAM 2.1 hardcodes the three feature grids for 1024-pixel inputs.
            self.predictor._bb_feat_sizes = [(128, 128), (64, 64), (32, 32)]

    def reset(self) -> None:
        """Release image embeddings and prompt state without unloading model weights."""
        self._box = self._size = None
        self.predictor.reset_predictor()

    def segment(
        self,
        frame: np.ndarray,
        box: tuple[float, float, float, float],
        *,
        positive: Points = (),
        negative: Points = (),
        ranked: bool = False,
    ) -> np.ndarray:
        """Segment one object on a uint8 BGR frame.

        Args:
            box: Left, top, right and bottom edges in input pixels.
            positive: Foreground points in input pixel coordinates (x, y).
            negative: Background points in the same coordinates.

        Returns:
            A uint8 mask at input resolution with foreground 255 and background 0.
        """
        self._box = self._size = None
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a uint8 BGR frame.")

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("Invalid segmentation box.")

        self._validate_points(positive, negative, w, h)
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        self.predictor.set_image(rgb)
        self._box = np.array(box, dtype=np.float32)
        self._size = (w, h)
        self._ranked = ranked
        return self._predict(positive, negative, ranked=ranked)

    @staticmethod
    def _validate_points(positive: Points, negative: Points, w: int, h: int) -> None:
        for x, y in (*positive, *negative):
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError("Point outside frame.")

    def refine(self, *, positive: Points = (), negative: Points = ()) -> np.ndarray:
        """Replace all point prompts on the current frame, retaining its box.

        Pass no points to restore the box-only prediction.

        Raises:
            RuntimeError: If no frame has been prepared.
        """
        if self._box is None or self._size is None:
            raise RuntimeError("Segment a frame before refinement.")
        self._validate_points(positive, negative, *self._size)
        return self._predict(positive, negative, ranked=self._ranked)

    def _predict(self, positive: Points, negative: Points, *, ranked=False) -> np.ndarray:
        points = (*positive, *negative)
        labels = [1] * len(positive) + [0] * len(negative)
        prompts = dict(
            box=self._box,
            point_coords=np.asarray(points, dtype=np.float32) if points else None,
            point_labels=np.asarray(labels, dtype=np.int32) if points else None,
        )
        masks, scores, _ = self.predictor.predict(**prompts, multimask_output=False)
        if not ranked:
            return masks[0].astype(np.uint8) * 255
        # SAM's multimask output can omit the original single-mask prediction.
        extra, confidence, _ = self.predictor.predict(**prompts, multimask_output=True)
        options = [*masks, *extra]
        index = select_mask(options, [*scores, *confidence], self._box, positive, negative)
        return options[index].astype(np.uint8) * 255
