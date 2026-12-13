"""Check atomic correction and undo without a model."""

import numpy as np
import pytest

from clipflow.segmentation.revisions import MaskRevision


@pytest.mark.parametrize("start", [0, 1, 2])
def test_undo_shares_only_unchanged_pixels(start):
    buf = np.zeros((1, 2), np.uint8)
    original = MaskRevision((buf,) * 3)

    def replacement():
        for i in range(start, 3):
            buf.fill(i + 1)
            yield i, buf

    edited = original.replace_tail(start, replacement())
    buf.fill(255)
    for i, mask in enumerate(edited.masks):
        assert (mask is original.masks[i]) == (i < start)
        assert np.all(mask == (0 if i < start else i + 1))
        with pytest.raises(ValueError):
            mask.setflags(write=True)
    assert not np.any(original.masks)


def test_failure_keeps_original_available():
    mask = np.ones((2, 1), np.uint8)
    original = MaskRevision((mask, mask))

    def broken():
        yield 0, mask
        raise RuntimeError("SAM failed")

    with pytest.raises(RuntimeError, match="SAM failed"):
        original.replace_tail(0, broken())
    for start, frames in [
        (-1, []),
        (2, []),
        (True, [(1, mask)]),
        (1, []),
        (1, [(0, mask)]),
        (1, [(1, mask), (2, mask)]),
        (1, [(1, mask.T)]),
        (1, [(1, mask.astype(float))]),
    ]:
        with pytest.raises(ValueError):
            original.replace_tail(start, frames)
    assert np.all(original.masks)
