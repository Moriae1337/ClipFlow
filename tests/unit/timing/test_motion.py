import numpy as np
import pytest

from clipflow.core.contracts.plan import TimelineClip
from clipflow.editing.cut.shot_timing import align_events
from clipflow.editing.cut.speed_policy import attach_ramp, resolve_ramps
from clipflow.editing.review.source_look import _measure_range


def clip():
    return dict(asset_path="v", source_start=4, source_end=5, timeline_start=2, timeline_end=4, speed=0.5)


def test_inspection_uses_existing_thumbnails(monkeypatch):
    def decode(path, start, end, *, observe):
        for t, value in enumerate([0, 0, 80, 85]):
            frame = np.full((10, 10, 3), value, np.uint8)
            observe(t / 4, frame, frame, 4)
        return dict(frames_checked=4, candidate_repeats=1)

    monkeypatch.setattr("clipflow.source.scenes.repeated_frames.inspect_repeated_frames", decode)
    extra, _, frames = _measure_range("v", 0, 1, [0.5], motion=True, repeats=False)
    assert set(frames) == {2} and "repeated_frames" not in extra
    report = extra["motion"]
    assert report["estimated_unique_fps"] == 3
    assert report["peaks"][0]["source_event"] == 0.5


def test_curve_lands_event_on_actual_frame():
    rates, ramps = resolve_ramps([dict(clip=0, entry=1.5, exit=0.5, speed=0.5)], None, 1)
    assert rates == [0.5]
    timing = dict(timing=dict(fps=30), safe_spans={"0": [[3, 6]]})
    events = [dict(clip=0, source_event=4.5, target_beat=3.013, action_span=[4.4, 4.6])]
    placed, reports = align_events([clip()], events, timing, 2, ramps)
    mapped = TimelineClip.model_validate(attach_ramp(placed[0], ramps[0]))
    assert mapped.time_map.sample_frames(60)[reports[0]["preview_frame"]] == pytest.approx(4.5)
    assert mapped.source_start != 4
    assert reports[0]["offset_ms"] == -13
    assert reports[0]["source_margin_after"] == pytest.approx(mapped.source_end - 4.6)


def test_sparse_retiming_matches_legacy_rates_and_curves():
    from clipflow.editing.cut.speed_policy import expand_retiming

    curve = dict(clip=2, entry=1.5, exit=0.5, speed=0.6, interpolation="film")
    speeds, ramps = expand_retiming([curve, dict(clip=0, speed=1.2)], 4)
    assert resolve_ramps(ramps, speeds, 4) == resolve_ramps([curve], [1.2, None, None, None], 4)
    assert expand_retiming([], 3) == ([1.0] * 3, [])
