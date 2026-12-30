"""Check procedural maps on the CPU render path."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.generators import FractalNoise
from clipflow.core.contracts.effects.visual_recipe import TrackMatte
from clipflow.picture.rendering.raster.matte import matte_frames


def test_procedural_matte():
    noise = FractalNoise(seed=28)
    v = next(matte_frames(TrackMatte(mode="luma", noise=noise), 2, 48, 32))
    assert v.shape == (32, 48) and 0 <= v.min() < v.max() <= 1
    for mode in ("luma", "alpha", "luma_inverted", "alpha_inverted"):
        a = next(matte_frames(TrackMatte(mode=mode, noise=noise), 2, 48, 32))
        np.testing.assert_allclose(a, 1 - v if mode.endswith("inverted") else v)


def test_source_conflicts():
    for source in ({}, dict(asset_path="a.png", noise={}), dict(noise={}, start_frame=1)):
        with pytest.raises(ValueError):
            TrackMatte(mode="luma", **source)
