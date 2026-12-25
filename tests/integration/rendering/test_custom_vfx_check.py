"""Check sampled Python effects without importing project scripts."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.custom_vfx import VFXContext, VFXParams
from clipflow.picture.effects.python.python_effect import check_custom_vfx


class Controls(VFXParams):
    weights: list[float]


def check(render, count=44, index=3, frame=None):
    ctx = VFXContext(width=7, height=5, fps=30, frame=index, frame_count=count)
    if frame is None:
        frame = np.full((5, 7, 4), 0.25, np.float32)
    return check_custom_vfx(render, frame, ctx, Controls(weights=[0.5]))


def test_reject_mutation_and_nonrepeatable_scratch_buffer():
    def mutate(frame, ctx, params):
        params.weights.append(1.0)
        return frame

    with pytest.raises(ValueError, match="mutated"):
        check(mutate)

    def overwrite(frame, ctx, params):
        frame.flags.writeable = True
        frame[:] = 0
        return frame

    source = np.ones((5, 7, 4), np.float32)
    with pytest.raises(ValueError, match="mutated"):
        check(overwrite, frame=source)
    assert source.min() == 1
    scratch = np.zeros_like(source)

    def drift(frame, ctx, params):
        scratch[:] += 0.05
        return scratch

    with pytest.raises(ValueError, match="revisiting"):
        check(drift)
