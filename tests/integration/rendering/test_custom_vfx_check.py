"""Check sampled Python effects without importing project scripts."""

import numpy as np
import pytest

from clipflow.contracts.custom_vfx import VFXContext, VFXParams
from clipflow.sdk import check_custom_vfx


class Controls(VFXParams):
    weights: list[float]


def check(render, count=44, index=3, frame=None):
    ctx = VFXContext(width=7, height=5, fps=30, frame=index, frame_count=count)
    if frame is None:
        frame = np.full((5, 7, 4), 0.25, np.float32)
    return check_custom_vfx(render, frame, ctx, Controls(weights=[0.5]))


@pytest.mark.parametrize("count", [1, 38, 44])
def test_probe_local_clock_and_identity(count):
    calls = []
    source = np.zeros((5, 7, 4), np.float32)

    def render(frame, ctx, params):
        calls.append(ctx.frame)
        assert params.weights == [0.5]
        assert not frame.flags.writeable
        return frame

    out = check(render, count, 0, source)
    assert calls == ([0, 0] if count == 1 else [0, count - 1, 0])
    assert not np.shares_memory(out, source)


@pytest.mark.parametrize(
    "operation, message",
    [
        (lambda a: a[..., :3], "context"),
        (lambda a: a.astype(float), "float32"),
        (lambda a: a * np.nan, "non-finite"),
        (lambda a: a * 5, "alpha"),
        (lambda a: a * np.float32([2, 1, 1, 1]), "premultiplied"),
        (lambda a: None, "float32"),
    ],
)
def test_reject_invalid_input_and_output(operation, message):
    with pytest.raises(ValueError, match=message):
        check(lambda a, c, p: operation(a))
    invalid = operation(np.full((5, 7, 4), 0.25, np.float32))
    if invalid is not None:
        with pytest.raises(ValueError, match=message):
            check(lambda *args: pytest.fail("Invalid input reached render"), frame=invalid)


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


def test_reject_lossy_json_controls():
    class Lossy(VFXParams):
        strength: float = 0.1

        def model_dump_json(self, **kwargs):
            return "{}"

    ctx = VFXContext(width=1, height=1, fps=30, frame=0, frame_count=1)
    with pytest.raises(ValueError, match="round trip"):
        check_custom_vfx(lambda a, c, p: a, np.zeros((1, 1, 4), np.float32), ctx, Lossy(strength=0.8))
