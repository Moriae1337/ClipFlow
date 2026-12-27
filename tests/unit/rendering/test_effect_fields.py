"""Check that reusable geometry cannot freeze the source or cross animation keys."""

from collections import OrderedDict

import numpy as np

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.picture.rendering.raster import draw_warps, fields


def test_warp_reuses_geometry_only(monkeypatch):
    stack = EffectStack(effects=[dict(kind="twirl", angle_deg=dict(keys=[
        dict(at=0, value=45), dict(at=1, value=90),
    ]))])
    first, later = [stack.sample(t, width=64, height=48, frame_count=10)[0] for t in (0, 0.5)]
    monkeypatch.setattr(fields, "_fields", OrderedDict())
    src = np.arange(48 * 64, dtype=np.float32).reshape(48, 64)
    previous = draw_warps.twirl(src, first)
    maps = draw_warps._twirl_maps(48, 64, first)
    assert draw_warps._twirl_maps(48, 64, first) is maps
    assert not maps[0].flags.writeable
    assert draw_warps._twirl_maps(48, 64, later) is not maps
    assert draw_warps._twirl_maps(48, 66, first) is not maps
    assert np.array_equal(draw_warps.twirl(src * 2, first), previous * 2)
    assert not np.array_equal(draw_warps.twirl(src, later), previous)


def test_field_cache_evicts_by_bytes_and_bypasses_oversize(monkeypatch):
    monkeypatch.setattr(fields, "_fields", OrderedDict())
    monkeypatch.setattr(fields, "_LIMIT", 16)

    @fields.cached_field
    def build(n):
        return np.empty(n, np.uint8), np.empty(n, np.uint8)

    a = build(4)
    b = build(3)
    assert build(4) is a
    build(2)
    assert build(4) is a
    assert build(3) is not b
    assert build(9) is not build(9)
