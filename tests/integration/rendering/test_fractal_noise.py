"""Check procedural maps on the CPU render path."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import DisplacementEffect, EffectStack
from clipflow.contracts.fractal_noise import FractalNoise
from clipflow.contracts.transition import TrackMatte
from clipflow.rendering.fractal_noise import noise_field
from clipflow.rendering.matte import matte_frames
from clipflow.rendering.stack_cpu import render_stack


def field(**kw):
    sample = FractalNoise(**kw).sample(0, width=48, height=32)
    return noise_field(sample, 48, 32)


def test_seed_and_octaves():
    a = field(seed=28)
    assert not np.array_equal(a, field(seed=29))
    assert not np.array_equal(a, field(seed=28, evolution=-0.5))
    np.testing.assert_array_equal(a, field(seed=28))
    np.testing.assert_array_equal(field(persistence=0), field(octaves=1))
    assert np.isfinite(field(seed=4294967295, scale=0.005, offset_x=-1000)).all()


@pytest.mark.parametrize(
    "options", [dict(scale=0), dict(seed=True), dict(octaves=9), dict(contrast=float("nan"))]
)
def test_bad_controls(options):
    with pytest.raises(ValueError):
        FractalNoise(**options)


def test_fill_and_matte():
    noise = FractalNoise(seed=28)
    stack = EffectStack(effects=[noise])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    layer = np.full((32, 48, 4), 0.5, np.float32)
    rgb = render_stack(layer, stack, 0, frame_count=2)
    yuv = render_stack(layer, stack, 0, frame_count=2, yuv=True)
    np.testing.assert_array_equal(rgb[..., 3], 0.5)
    np.testing.assert_array_equal(yuv[..., 1:3], 64)
    np.testing.assert_allclose(yuv[..., 0], 8 + 219 * rgb[..., 0])
    for mode in ("luma", "alpha", "luma_inverted", "alpha_inverted"):
        a = next(matte_frames(TrackMatte(mode=mode, noise=noise), 2, 48, 32))
        v = rgb[..., 0] * 2
        np.testing.assert_allclose(a, 1 - v if mode.endswith("inverted") else v)


@pytest.mark.parametrize("cls", [DisplacementEffect, TrackMatte])
def test_source_conflicts(cls):
    extra = (
        dict(mode="luma") if cls is TrackMatte else dict(kind="displacement_map", amount_x=0.1, amount_y=0)
    )
    for source in ({}, dict(asset_path="a.png", noise={}), dict(noise={}, start_frame=1)):
        with pytest.raises(ValueError):
            cls(**extra, **source)


def test_procedural_maps_without_reader():
    layer = np.ones((32, 48, 4), np.float32)
    layer[..., 0] = np.arange(48) / 48
    noise = FractalNoise(contrast=0, brightness=0.5)
    op = dict(kind="displacement_map", noise=noise, amount_x=1 / 32, amount_y=0)
    moved = render_stack(layer, EffectStack(effects=[op]), 0, frame_count=2)
    np.testing.assert_allclose(np.abs(moved[:, 1:-1, 0] - layer[:, 1:-1, 0]), 1 / 48, atol=1e-6)
    op = dict(kind="compound_blur", blur_map=noise, max_sigma=0.04)
    blurred = render_stack(layer, EffectStack(effects=[op]), 0, frame_count=2)
    assert blurred[0, 0, 0] > 0


def test_independent_channels_and_neutral_map():
    op = FractalNoise(seed=28).sample(0.5, width=48, height=32)
    assert not np.array_equal(noise_field(op, 48, 32), noise_field(op, 48, 32, channel=1))
    layer = np.random.default_rng(28).random((32, 48, 4), dtype=np.float32)
    layer[..., 3] = 1
    effect = dict(kind="displacement_map", noise=dict(contrast=0))
    np.testing.assert_array_equal(render_stack(layer, EffectStack(effects=[effect]), 0, frame_count=2), layer)


def test_sample_checks_overshoot():
    n = FractalNoise(
        scale=dict(
            keys=[
                dict(at=0, value=0.2, outgoing=dict(value=-2)),
                dict(at=1, value=0.2, incoming=dict(value=-2)),
            ]
        )
    )
    with pytest.raises(ValueError, match="scale"):
        n.sample(0.5, width=48, height=32)
