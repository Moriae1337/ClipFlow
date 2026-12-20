"""Check custom effect clocks and controls without importing a plugin runner."""

import numpy as np
import pytest
from pydantic import Field, ValidationError

from clipflow.contracts.custom_vfx import RenderFrame, VFXContext, VFXParams


class Params(VFXParams):
    strength: float = Field(default=0.5, ge=0, le=1)


def context(**overrides):
    values = dict(width=640, height=360, fps=30, frame=0, frame_count=4)
    return VFXContext(**(values | overrides))


@pytest.mark.parametrize("count", [1, 4, 38, 44])
def test_local_clock(count):
    frames = [context(frame=i, frame_count=count) for i in range(count)]
    assert [item.progress for item in frames] == [i / count for i in range(count)]
    assert frames[-1].progress < 1
    assert frames[-1].duration_s == pytest.approx(count / 30)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(width=0),
        dict(height=-1),
        dict(fps=0),
        dict(fps=float("inf")),
        dict(frame_count=0),
        dict(frame=-1),
        dict(frame=4),
        dict(frame=True),
        dict(frame=1.5),
        dict(start_frame=69),
    ],
)
def test_invalid_context(overrides):
    with pytest.raises(ValidationError):
        context(**overrides)


def test_controls_round_trip():
    params = Params(strength=0.75)
    assert Params.model_validate_json(params.model_dump_json()) == params
    with pytest.raises(ValidationError):
        params.strength = 0.1
    for values in [dict(strength=-1), dict(strength=float("nan")), dict(strength="0.5"), dict(typo=0)]:
        with pytest.raises(ValidationError):
            Params(**values)


def test_example_single_frame_function():
    def fade(frame: np.ndarray, ctx: VFXContext, controls: Params) -> np.ndarray:
        return frame * np.float32(1 - ctx.progress * controls.strength)

    render: RenderFrame[Params] = fade
    frame = np.full((9, 16, 4), 0.5, dtype=np.float32)
    ctx = context(width=16, height=9, frame=2)
    out = render(frame, ctx, Params())
    assert np.all(frame == 0.5)
    assert out.shape == frame.shape and out.dtype == frame.dtype
    assert np.all(out == 0.375)
