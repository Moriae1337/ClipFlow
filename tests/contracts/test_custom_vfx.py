"""Check custom effect clocks and controls without importing a plugin runner."""

import pytest

from clipflow.core.contracts.effects.custom_vfx import VFXContext


def context(**overrides):
    values = dict(width=640, height=360, fps=30, frame=0, frame_count=4)
    return VFXContext(**(values | overrides))


@pytest.mark.parametrize("count", [4])
def test_local_clock(count):
    frames = [context(frame=i, frame_count=count) for i in range(count)]
    assert [item.progress for item in frames] == [i / count for i in range(count)]
    assert frames[-1].progress < 1
    assert frames[-1].duration_s == pytest.approx(count / 30)
