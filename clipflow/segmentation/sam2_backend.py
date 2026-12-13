"""Run optional SAM 2.1 image segmentation with local checkpoints."""

import os
from pathlib import Path

import numpy as np

MODELS = {
    "tiny": ("sam2.1_hiera_t.yaml", "tiny.pt"),
    "base_plus": ("sam2.1_hiera_b+.yaml", "base_plus.pt"),
}


class SamSegmenter:
    """Generate foreground masks using local SAM 2.1 weights."""

    def __init__(self, model: str = "tiny"):
        if model not in MODELS:
            raise ValueError(f"Unknown SAM model: {model}")

        config, filename = MODELS[model]
        root = Path(os.environ.get("CLIPFLOW_SAM_DIR", ".clipflow-models/segmentation"))
        weights = root / filename
        if not weights.is_file():
            raise FileNotFoundError(f"Missing SAM weights: {weights}")

        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError("SAM 2.1 dependencies are unavailable.") from exc

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        network = build_sam2(
            f"configs/sam2.1/{config}",
            str(weights),
            device=self.device,
            apply_postprocessing=False,
        )
        self.predictor = SAM2ImagePredictor(network)

    def segment(self, frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
        """Segment one object on a uint8 BGR frame.

        :param box: Left, top, right and bottom edges in input pixels.
        :returns: A uint8 mask at input resolution with foreground 255 and background 0.
        """
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a uint8 BGR frame.")

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("Invalid segmentation box.")

        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        self.predictor.set_image(rgb)
        masks, _, _ = self.predictor.predict(
            box=np.asarray(box, dtype=np.float32),
            multimask_output=False,
        )
        return masks[0].astype(np.uint8) * 255
