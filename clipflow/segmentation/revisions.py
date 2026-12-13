"""Keep independent mask revisions for shot-local corrections."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


def _snapshot(mask: np.ndarray, shape: tuple[int, ...] | None) -> np.ndarray:
    """Store pixels in immutable bytes so callers cannot re-enable writes."""
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty 2D uint8 mask.")
    if shape is not None and mask.shape != shape:
        raise ValueError("Mask resolution mismatch.")
    return np.ndarray(mask.shape, dtype=np.uint8, buffer=mask.tobytes())


@dataclass(frozen=True, eq=False)
class MaskRevision:
    """Snapshot a nonempty shot. Retain this revision to undo later edits."""

    masks: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        frozen = []
        for mask in self.masks:
            frozen.append(_snapshot(mask, frozen[0].shape if frozen else None))
        if not frozen:
            raise ValueError("Expected at least one mask.")
        object.__setattr__(self, "masks", tuple(frozen))

    def replace_tail(self, start_frame: int, masks: Iterable[tuple[int, np.ndarray]]) -> "MaskRevision":
        """Share earlier masks and snapshot a complete replacement from start_frame.

        :raises ValueError: If indices, length or resolution do not match the shot.
        """
        count = len(self.masks)
        if type(start_frame) is not int or not 0 <= start_frame < count:
            raise ValueError("Invalid start_frame.")
        updated = list(self.masks[:start_frame])
        for index, mask in masks:
            if type(index) is not int or index != len(updated) or index >= count:
                raise ValueError(f"Unexpected replacement frame {index}.")
            updated.append(_snapshot(mask, self.masks[0].shape))
        if len(updated) != count:
            raise ValueError("Incomplete replacement.")
        # All pixels are already frozen. Re-running the constructor would copy the prefix.
        result = object.__new__(MaskRevision)
        object.__setattr__(result, "masks", tuple(updated))
        return result
