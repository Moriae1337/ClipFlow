from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.application.editing.motion_review import motion_review
from clipflow.rendering import interpolation
from clipflow.rendering.frame_decoder import DecodedFrame
from clipflow.rendering.interpolation_policy import candidate_issue


def pair():
    a = np.zeros((180, 320, 3), np.uint8)
    a[50:130, 20:60] = 200
    return a, np.roll(a, 80, axis=1)


def test_candidate_controls():
    a, b = pair()
    assert candidate_issue(a, b, a, 0.5) is None
    assert candidate_issue(a, b, (a + b) // 2, 0.5) == "ghost"
    assert candidate_issue(a, b, np.roll(a, 180, axis=1), 0.5) == "warp"


@pytest.mark.parametrize("mode", ["auto", "rife"])
def test_report_on_preview_clock(monkeypatch, mode):
    pytest.importorskip("av")
    a, b = pair()
    left, right = [DecodedFrame(i, SimpleNamespace(to_ndarray=lambda format, f=f: f))
                   for i, f in enumerate((a, b))]
    plan = SimpleNamespace(music_start=10, clips=[SimpleNamespace(time_map=True, timeline_start=11)])
    with motion_review(plan) as report:
        session = interpolation.InterpolationSession()
        session.rife_available = True
        session.models["rife"] = SimpleNamespace(interpolate=lambda a, b, alpha: np.roll(a, 180, axis=1))
        session.begin_clip(0, 30)
        result = session.observe(session.select(mode, left, right, 0.5, 0, 2))
    assert (result is left) == (mode == "auto")
    assert report["mapped_decisions"]["inference_calls"] == 1
    assert report["mapped_decisions"].get("quality_hold", 0) == int(mode == "auto")
    assert report["motion_review"][0]["samples"][0]["preview_seconds"] == 1


def test_half_speed_holds_surface_a_comparison():
    clip = SimpleNamespace(time_map=True, timeline_start=0, interpolation="off")
    with motion_review(SimpleNamespace(music_start=0, clips=[clip])) as report:
        session = interpolation.InterpolationSession()
        session.begin_clip(0, 0)
        for stamp in (0, 0, 1, 1):
            session.observe(DecodedFrame(stamp, None))
    assert "rife" in report["motion_review"][0]["notes"][0]


def test_no_mapped_overhead():
    with motion_review(SimpleNamespace(clips=[SimpleNamespace(time_map=None)])) as report:
        assert report == {}


@pytest.mark.parametrize("mode", ["auto", "rife", "film"])
def test_rounded_in_point_keeps_first_picture_instead_of_previous_scene(mode):
    before = DecodedFrame(6.7, None)
    kept = DecodedFrame(6.733333333, None)
    session = interpolation.InterpolationSession()
    assert session.select(mode, before, kept, 6.733333, 6.733333, 7) is kept
    assert session.select(mode, before, kept, 6.733333, 6.733333, kept.timestamp) is before


def test_blend_warning_does_not_discard_motion():
    pytest.importorskip("av")
    a, b = pair()
    left, right = [DecodedFrame(i, SimpleNamespace(to_ndarray=lambda format, f=f: f))
                   for i, f in enumerate((a, b))]
    plan = SimpleNamespace(music_start=10, clips=[SimpleNamespace(time_map=True, timeline_start=11)])
    with motion_review(plan, targets={0: dict(source_event=0.5, target_beat=11)}) as report:
        session = interpolation.InterpolationSession()
        session.rife_available = True
        session.models["rife"] = SimpleNamespace(interpolate=lambda a, b, alpha: (a + b) // 2)
        session.begin_clip(0, 30)
        result = session.observe(session.select("auto", left, right, 0.5, 0, 2))
    assert result.timestamp == 0.5
    row = report["motion_review"][0]
    assert row["event"]["offset_ms"] == 0
    assert row["issues"]["ghost"] == 1
    assert not row["samples"][0]["replaced"]


def test_auto_without_weights(monkeypatch, tmp_path):
    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    a, b = pair()
    left, right = [DecodedFrame(i, SimpleNamespace(to_ndarray=lambda format, f=f: f))
                   for i, f in enumerate((a, b))]
    with interpolation.interpolation_report() as counts:
        session = interpolation.InterpolationSession()
        assert session.select("auto", left, right, 0.5, 0, 2) is left
    assert counts == {"missing_weights": 1}


@pytest.mark.parametrize("issue", ["local_warp", "ghost"])
def test_local_warnings_retain_auto_frame(issue):
    pytest.importorskip("av")
    a, b = pair()
    image = a.copy()
    if issue == "local_warp":
        image[20:60, 200:240] = 230
    else:
        image[60:92, 24:56] = 100
    left, right = [DecodedFrame(i, SimpleNamespace(to_ndarray=lambda format, f=f: f))
                   for i, f in enumerate((a, b))]
    plan = SimpleNamespace(music_start=0, clips=[SimpleNamespace(time_map=True, timeline_start=0)])
    with motion_review(plan) as report:
        session = interpolation.InterpolationSession()
        session.rife_available = True
        session.models["rife"] = SimpleNamespace(interpolate=lambda a, b, alpha: image)
        session.begin_clip(0, 0)
        result = session.observe(session.select("auto", left, right, 0.5, 0, 2))
    assert result.timestamp == 0.5
    row = report["motion_review"][0]
    assert row["issues"] == {issue: 1}
    assert not row["samples"][0]["replaced"]
