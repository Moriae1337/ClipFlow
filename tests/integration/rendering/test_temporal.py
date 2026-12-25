"""Check causal frame selection and interval isolation."""

from contextlib import closing

import numpy as np
import pytest

from clipflow.picture.effects.programs.program import EffectProgram, render_program
from clipflow.picture.rendering.raster.draw_temporal import FrameHistory


def draw(steps, frames=None, budget=1024):
    program = EffectProgram(frames=7, rate=dict(numerator=30000, denominator=1001), steps=steps)
    result = {}
    with closing(FrameHistory(program, frames, memory_bytes=budget)) as state:
        for i in sorted(state.required) if frames is not None else range(7):
            a = np.full((1, 3, 4), i / 8, np.float32)
            a[..., 3] = 1
            out = render_program(a, program, i, history=state)
            if frames is None or i in frames:
                result[i] = out.copy()
    return result


def test_temporal_field_and_sparse_spill():
    field = dict(id="lag", kind="time_displacement", params=dict(lag=2), start=1)
    np.testing.assert_allclose(draw([field])[4][0, :, 0] * 8, [4, 3, 2])
    steps = [
        dict(id="invert", kind="invert"),
        dict(id="a", kind="trails", params=dict(decay=1, copies=2)),
        field,
        dict(id="hold", kind="posterize_time", params=dict(hold=2)),
    ]
    full = draw(steps)
    sparse = draw(steps, [6, 3], budget=0)
    for i in sparse:
        np.testing.assert_array_equal(full[i], sparse[i])
    np.testing.assert_allclose(full[6][0, :, 0] * 8, [4, 5, 6])


def test_invalid_time_controls():
    for kind, params in [
        ("echo", dict(copies=8, delay=4)),
        ("posterize_time", dict(hold=1.5)),
        ("strobe_light", dict(period=2, on=3)),
        ("trails", dict(decay=1.2)),
    ]:
        with pytest.raises(ValueError):
            draw([dict(id="t", kind=kind, params=params)])
