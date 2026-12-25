"""Check procedural maps on the CPU render path."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.fractal_noise import FractalNoise
from clipflow.core.contracts.effects.visual_recipe import TrackMatte
from clipflow.picture.rendering.raster.matte import matte_frames
from clipflow.picture.rendering.raster.stack_cpu import render_stack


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


@pytest.mark.parametrize("cls", [TrackMatte])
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
