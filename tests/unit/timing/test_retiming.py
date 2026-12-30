"""Check speed changes and their interpolation policy."""

import pytest

from clipflow.core.contracts.retiming import playback_duration
from clipflow.core.contracts.time_map import FrameSelection
from clipflow.picture.rendering.enhance.interpolation import InterpolationDecision, decide_interpolation
from tests.helpers.evidence import select_frame


def test_invalid_playback_values():
    with pytest.raises(ValueError):
        playback_duration(2.0, float("nan"))
    with pytest.raises(ValueError):
        playback_duration(float("nan"))


def test_disabled_interpolation_keeps_native_frame_selection():
    frame = FrameSelection(120, 121, 0.45)
    assert decide_interpolation(frame, enabled=False, scene_cut=False) == InterpolationDecision("native", frame)


def test_cut_protects_gap_until_next_source_timestamp():
    stamps = (0.0, 0.04, 0.12)
    before = decide_interpolation(select_frame(stamps, 0.119), enabled=True, scene_cut=True)
    at_cut = decide_interpolation(select_frame(stamps, 0.12), enabled=True, scene_cut=True)
    assert before.action == "cut"
    assert before.frame.left == 1
    assert at_cut == InterpolationDecision("original", FrameSelection(2, 2, 0.0))
