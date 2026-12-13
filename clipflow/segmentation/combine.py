"""Combine aligned eight-bit coverage fields without changing their inputs."""

from typing import Literal, get_args

import cv2
import numpy as np

MaskOperation = Literal["union", "subtract", "intersect", "multiply", "invert"]


def validate_operands(operation: MaskOperation, *, has_right: bool) -> None:
    """Reject unknown operations and missing or unused operands before decoding."""
    if operation not in get_args(MaskOperation):
        raise ValueError(f"Unknown mask operation: {operation}")
    if operation == "invert" and has_right:
        raise ValueError("Invert requires exactly one mask.")
    if operation != "invert" and not has_right:
        raise ValueError(f"{operation} requires two masks.")


def _check_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.size or mask.dtype != np.uint8:
        raise ValueError("Expected a nonempty 2D uint8 mask.")


def combine_masks(a: np.ndarray, b: np.ndarray | None = None, *, operation: MaskOperation) -> np.ndarray:
    """Return independent coverage with saturated subtraction and rounded multiplication."""
    validate_operands(operation, has_right=b is not None)
    _check_mask(a)
    if b is None:
        return 255 - a
    _check_mask(b)
    if a.shape != b.shape:
        raise ValueError("Mask resolution mismatch.")
    if operation == "union":
        return np.maximum(a, b)
    if operation == "subtract":
        return cv2.subtract(a, b)
    if operation == "intersect":
        return np.minimum(a, b)
    return cv2.multiply(a, b, scale=1 / 255)
