"""Load local SAM 2.1 predictors and segment individual frames."""

import os
from pathlib import Path
from typing import Optional

import numpy as np

from clipflow.infrastructure.model_paths import model_directory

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
        config, weights, self.device, overrides = resolve_model(model)
        self.model_name, self.resolution = _preset(model)
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError("SAM 2.1 dependencies are unavailable.") from exc

        network = build_sam2(
            config,
            str(weights),
            device=self.device,
            hydra_overrides_extra=overrides,
            apply_postprocessing=False,
        )
        self.predictor = SAM2ImagePredictor(network)
        if self.resolution == 512:
            # SAM 2.1 hardcodes the three feature grids for 1024-pixel inputs.
            self.predictor._bb_feat_sizes = [(128, 128), (64, 64), (32, 32)]
        self._box: Optional[np.ndarray] = None
        self._size: Optional[tuple[int, int]] = None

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

        :param box: Left, top, right and bottom edges in input pixels.
        :param positive: Foreground points in input pixel coordinates (x, y).
        :param negative: Background points in the same coordinates.
        :returns: A uint8 mask at input resolution with foreground 255 and background 0.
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
        return self._predict(positive, negative, ranked=ranked)

    @staticmethod
    def _validate_points(positive: Points, negative: Points, w: int, h: int) -> None:
        for x, y in (*positive, *negative):
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError("Point outside frame.")

    def refine(self, *, positive: Points = (), negative: Points = ()) -> np.ndarray:
        """Replace all point prompts on the current frame, retaining its box.

        Pass no points to restore the box-only prediction.
        :raises RuntimeError: If no frame has been prepared.
        """
        if self._box is None or self._size is None:
            raise RuntimeError("Segment a frame before refinement.")
        self._validate_points(positive, negative, *self._size)
        return self._predict(positive, negative)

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
