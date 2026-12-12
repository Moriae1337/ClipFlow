"""Local window invariants without model calls or external media."""

import numpy as np
import pytest

from clipflow.scenes import WindowMotionProfile
from clipflow.scenes.refinement.motion_window import TemporalWindowSelector
from clipflow.scenes.adapters.motion import MotionProfileBuilder


def profile(activity=0.0):
    times = np.arange(.1, 4, .1)
    return WindowMotionProfile(times, np.zeros((len(times), 12)),
                         np.full(len(times), activity), np.ones(len(times)))


def test_static_scene_keeps_preferred_window():
    assert TemporalWindowSelector().select(profile(), [(0, 4)], 1, .7) == pytest.approx((.7, 1.7))


def test_ending_uses_latest_viable_span():
    assert TemporalWindowSelector().select(profile(), [(0, 1.2), (2, 4)], 1, 0, True) == (3, 4)


def test_window_does_not_bridge_internal_cut():
    assert TemporalWindowSelector().select(profile(), [(0, .8), (1, 1.8)], 1, .4) is None


def test_fallback_is_clamped_to_safe_span():
    assert TemporalWindowSelector().select(profile(), [(2, 4)], 1, 0) == (2, 3)


def test_directional_event_is_included_with_context():
    p = profile(10)
    p.histograms[24:27, 0] = 20
    start, end = TemporalWindowSelector().select(p, [(0, 4)], 1, 0)
    assert start < 2.5 < end
    assert end - start == pytest.approx(1)
    assert 0 <= start < end <= 4


def test_empty_profile_preserves_timing():
    empty = MotionProfileBuilder().build()
    assert TemporalWindowSelector().select(empty, [(0, 2)], .5, .3) == pytest.approx((.3, .8))


@pytest.mark.parametrize('value', [0, -1, float('nan')])
def test_invalid_duration_is_rejected(value):
    with pytest.raises(ValueError):
        TemporalWindowSelector().select(profile(), [(0, 4)], value, 0)
