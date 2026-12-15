import numpy as np
import pytest

from clipflow.application.editing.event_alignment import align_events
from clipflow.application.editing.models import SequenceNeed
from clipflow.application.editing.motion import inspect_motion_window
from clipflow.application.editing.retiming import apply_ramps, attach_ramp, draft_plan, resolve_ramps
from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.planning.library_fusion import LibraryEditorialClip


def clip():
    return dict(asset_path="v", source_start=4, source_end=5, timeline_start=2, timeline_end=4, speed=0.5)


def test_inspection_uses_existing_thumbnails(monkeypatch):
    def decode(path, start, end, *, observe):
        for t, value in enumerate([0, 0, 80, 85]):
            observe(t / 4, np.full((10, 10, 3), value, np.uint8))
        return dict(frames_checked=4, candidate_repeats=1)

    monkeypatch.setattr("clipflow.scenes.inspect_repeated_frames", decode)
    report = inspect_motion_window("v", 0, 1)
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


@pytest.mark.parametrize("change", [dict(clip=True), dict(clip=1), dict(entry=0), dict(exit=float("inf")),
                                    dict(speed=0.6), dict(interpolation="bad")])
def test_invalid_request(change):
    row = dict(clip=0, entry=1, exit=1) | change
    with pytest.raises(ValueError):
        resolve_ramps([row], [0.5], 1)


def test_catalog_ramps_preserve_draft_and_dialogue():
    row = dict(entry=1.3, exit=0.7, speed=0.5)
    need = SequenceNeed(purpose="jump", visual_query="jump", supporting_shot_ids=["x"], ramp=row)
    proposal = LibraryEditorialClip(shot_id="a" * 64, duration_seconds=2, purpose="jump",
                                   transition_reason="beat", ramp=row)
    assert need.ramp == proposal.ramp
    plan = EditPlan(music_path="a", music_start=2, music_end=4,
                    clips=[dict(clip(), source_end=6, speed=1)])
    applied = apply_ramps(plan, [need.ramp])
    assert applied.clips[0].source_start == 4.5
    assert draft_plan(applied).clips[0].interpolation == "off"
    assert applied.clips[0].interpolation == "auto"
    assert draft_plan(plan) is plan
    voiced = EditPlan(**dict(plan.model_dump(), dialogue_overlays=[
        dict(asset_path="a", source_start=1, source_end=2, timeline_start=2.5)]))
    assert apply_ramps(voiced, [need.ramp]) == voiced


@pytest.mark.parametrize("mode", ["off", "auto", "rife", "film"])
def test_constant_interpolation_preserves_linear_timing(mode):
    from clipflow.application.editing.retiming import expand_retiming

    row = dict(clip=0, speed=0.5, interpolation=mode)
    rates, ramps = expand_retiming([row], 1)
    assert rates == [0.5] and "entry" not in row
    _, curves = resolve_ramps(ramps, rates, 1)
    item = TimelineClip.model_validate(attach_ramp(clip(), curves[0]))
    assert item.interpolation == mode and item.speed == 1
    assert item.time_map.sample_frames(4) == pytest.approx([4, 4.25, 4.5, 4.75])


def test_sparse_retiming_matches_legacy_rates_and_curves():
    from clipflow.application.editing.retiming import expand_retiming

    curve = dict(clip=2, entry=1.5, exit=0.5, speed=0.6, interpolation="film")
    speeds, ramps = expand_retiming([curve, dict(clip=0, speed=1.2)], 4)
    assert resolve_ramps(ramps, speeds, 4) == resolve_ramps([curve], [1.2, None, None, None], 4)
    assert expand_retiming([], 3) == ([1.0] * 3, [])


@pytest.mark.parametrize("rows", [
    [dict(clip=0, speed=0.5)] * 2,
    [dict(clip=1, speed=1.5)],
    [dict(clip=0, speed=0.5, entry=1.5)],
    [dict(clip=0, speed=False)],
    [dict(clip=0, interpolation="auto")],
    [dict(clip=0, speed=None, interpolation="rife")],
    [dict(clip=0, speed=0.5, interpolation="unknown")],
])
def test_sparse_retiming_rejects_invalid_entries(rows):
    from clipflow.application.editing.retiming import expand_retiming

    with pytest.raises(ValueError):
        expand_retiming(rows, 1)
