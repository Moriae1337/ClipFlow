"""Track a single foreground object through one prepared shot."""

from collections.abc import Iterator

import numpy as np

from clipflow.segmentation.sam2_backend import build_video_predictor


class SamVideoTracker:
    """Reuse the video predictor while keeping each shot's memory separate."""

    def __init__(self, model: str = "balanced"):
        self.predictor = build_video_predictor(model)

    def track(self, video_path: str, initial_mask: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
        """Yield shot-local frame indices and uint8 masks in playback order.

        :param video_path: One shot in SAM input format, such as a directory of numbered JPEGs.
        :param initial_mask: Nonempty 2D boolean or uint8 mask. Nonzero pixels are foreground.
        :raises RuntimeError: If SAM skips, repeats or misaligns frames.
        """
        if (
            not isinstance(initial_mask, np.ndarray)
            or initial_mask.ndim != 2
            or initial_mask.dtype not in (np.bool_, np.uint8)
            or not initial_mask.any()
        ):
            raise ValueError("Expected a nonempty 2D boolean or uint8 foreground mask.")

        seed = initial_mask > 0
        state = self.predictor.init_state(video_path=video_path, offload_video_to_cpu=True)
        try:
            if seed.shape != (state["video_height"], state["video_width"]):
                raise ValueError("Initial mask must match the shot resolution.")
            count = state["num_frames"]
            if count < 1:
                raise ValueError("Expected at least one frame.")
            self.predictor.add_new_mask(inference_state=state, frame_idx=0, obj_id=1, mask=seed)
            expected = 0
            for index, _, masks in self.predictor.propagate_in_video(state):
                if index != expected or index >= count:
                    raise RuntimeError(f"Unexpected SAM frame {index}, expected {expected} of {count}.")
                if masks.shape != (1, 1, *seed.shape):
                    raise RuntimeError(f"Invalid SAM mask dimensions at frame {index}.")
                if index == 0:
                    # SAM resamples its seed internally. Keep the user's original contour.
                    mask = seed.astype(np.uint8) * 255
                else:
                    mask = (masks[0, 0] > 0).byte().cpu().numpy()
                    mask *= 255
                expected += 1
                yield index, mask
            if expected != count:
                raise RuntimeError(f"SAM returned {expected} of {count} frames.")
        finally:
            self.predictor.reset_state(state)
