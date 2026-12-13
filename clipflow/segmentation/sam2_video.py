"""Track a single foreground object through one prepared shot."""

from collections.abc import Iterator

import numpy as np

from clipflow.segmentation.sam2_backend import build_video_predictor


class SamVideoTracker:
    """Reuse the video predictor while keeping each shot's memory separate."""

    def __init__(self, model: str = "balanced"):
        self.predictor = build_video_predictor(model)

    def track(
        self, video_path: str, initial_mask: np.ndarray, *, start_frame: int = 0
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Track from one selected frame and yield uint8 masks in playback order.

        :param video_path: One shot in SAM input format, such as a directory of numbered JPEGs.
        :param initial_mask: Nonempty 2D boolean or uint8 mask. Nonzero pixels are foreground.
        :param start_frame: Zero-based seed index within the shot. Earlier masks are buffered in RAM.
        :raises RuntimeError: If SAM skips, repeats or misaligns frames.
        """
        yield from self._track(video_path, initial_mask, start_frame, include_prefix=True)

    def track_forward(
        self, video_path: str, initial_mask: np.ndarray, *, start_frame: int
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield the corrected frame and subsequent masks with shot-local indices."""
        yield from self._track(video_path, initial_mask, start_frame, include_prefix=False)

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
        state = self.predictor.init_state(video_path=video_path, offload_video_to_cpu=True)
        try:
            if seed.shape != (state["video_height"], state["video_width"]):
                raise ValueError("Initial mask must match the shot resolution.")
            count = state["num_frames"]
            if count < 1:
                raise ValueError("Expected at least one frame.")
            if start_frame >= count:
                raise ValueError("start_frame outside shot.")
            self.predictor.add_new_mask(inference_state=state, frame_idx=start_frame, obj_id=1, mask=seed)
            if include_prefix and start_frame:
                backward = list(self._propagate(state, seed, range(start_frame, -1, -1)))
                # Both passes include the seed. Only the last-frame case needs it from this pass.
                while len(backward) > 1:
                    yield backward.pop()
                if start_frame == count - 1:
                    yield backward.pop()
                    return
                backward.clear()
            yield from self._propagate(state, seed, range(start_frame, count))
        finally:
            self.predictor.reset_state(state)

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
