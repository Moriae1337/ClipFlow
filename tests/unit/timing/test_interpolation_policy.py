import pytest

from clipflow.contracts.time_map import FrameSelection, select_frame
from clipflow.rendering.interpolation_policy import InterpolationDecision, decide_interpolation


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize(
    "enabled,cut,repeated,expected",
    [
        (False, False, False, "native"),
        (False, False, True, "native"),
        (False, True, False, "cut"),
        (False, True, True, "cut"),
        (True, False, False, "interpolate"),
        (True, False, True, "repeat"),
        (True, True, False, "cut"),
        (True, True, True, "cut"),
    ],
)
def test_interpolation_priority(single, enabled, cut, repeated, expected):
    frame = FrameSelection(120, 120, 0.0) if single else FrameSelection(120, 121, 0.45)
    decision = decide_interpolation(frame, enabled=enabled, scene_cut=cut, repeated=repeated)
    assert decision == InterpolationDecision("original" if single else expected, frame)


def test_interpolation_requires_no_repeat_evidence_by_default():
    frame = select_frame((0.0, 0.04, 0.12), 0.06)
    assert decide_interpolation(frame, enabled=True).action == "interpolate"
    assert decide_interpolation(frame, enabled=False).action == "native"


def test_cut_protects_gap_until_next_source_timestamp():
    stamps = (0.0, 0.04, 0.12)
    before = decide_interpolation(select_frame(stamps, 0.119), enabled=True, scene_cut=True)
    at_cut = decide_interpolation(select_frame(stamps, 0.12), enabled=True, scene_cut=True)
    assert before.action == "cut"
    assert before.frame.left == 1
    assert at_cut == InterpolationDecision("original", FrameSelection(2, 2, 0.0))
