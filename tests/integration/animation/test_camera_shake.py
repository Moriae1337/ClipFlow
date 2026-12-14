"""Verify procedural motion, edge modes, alignment and serialized replay."""

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.contracts.effect_stack import CameraShakeEffect, EffectStack
from clipflow.contracts.layer_effects import MotionBlur
from clipflow.contracts.plan import EditPlan
from clipflow.rendering.stack_cpu import render_stack


def pose(shake, t):
    return shake.sample(t, width=160, height=100).transform


@pytest.mark.parametrize("size", [(640, 360), (360, 640), (1, 1)])
def test_vertical_hit_and_decay(size):
    shake = CameraShakeEffect(amplitude=0.05, direction_deg=90, rotation_deg=-2)
    op = shake.sample(0, width=size[0], height=size[1])
    assert op.mode == "mirror"
    assert op.transform.offset_x_px == pytest.approx(0)
    assert op.transform.offset_y_px == pytest.approx(0.05 * min(size))
    assert op.transform.rotation_deg == -2
    last = pose(shake, 1)
    assert (last.offset_x_px, last.offset_y_px, last.rotation_deg) == (0, 0, 0)


def test_quadrature_and_fixed_decay():
    shake = CameraShakeEffect(amplitude=0.1, cycles=1, cross_ratio=0.25, decay=0)
    assert pose(shake, 0.25).offset_y_px == pytest.approx(2.5)
    assert pose(shake, 0.5).offset_x_px == pytest.approx(-10)
    assert pose(shake, 1) == pose(shake, 0)
    assert pose(CameraShakeEffect(amplitude=0.1, cycles=1), 0.5).offset_x_px == pytest.approx(-2.5)


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_beat_and_rate_round_trip(fps):
    data = dict(
        music_path="m.wav",
        music_start=4,
        music_end=6,
        transition_fps=fps,
        clips=[
            dict(asset_path="a.mp4", source_start=0, source_end=1, timeline_start=i, timeline_end=i + 1)
            for i in (4, 5)
        ],
        transitions=[
            dict(
                after_clip=0,
                alignment="start",
                duration_frames=fps // 2,
                beat_time=5,
                incoming={"effects": [dict(kind="camera_shake", cycles=2)]},
            )
        ],
    )
    plan = EditPlan.model_validate(data)
    loaded = EditPlan.model_validate_json(plan.model_dump_json())
    assert loaded == plan
    (w,) = loaded.transition_windows()
    assert w.cut == w.start == fps and w.end == fps + fps // 2
    shake = loaded.transitions[0].incoming.effects[0]
    assert pose(shake, w.progress(fps)).offset_x_px == 2
    assert pose(shake, w.progress(fps + fps // 6)).offset_x_px == pytest.approx(-4 / 9)


def test_curve_and_motion_blur():
    layer = np.ones((10, 10, 4), np.float32)
    layer[:, :, 0] = np.arange(10)
    shake = CameraShakeEffect(
        cycles=1, decay=0, amplitude={"keys": [{"at": 0, "value": 0.2}, {"at": 1, "value": 0.4}]}
    )
    stack = EffectStack(effects=(shake,), motion_blur=MotionBlur(samples=2, shutter_degrees=360))
    assert stack.sample(0, width=10, height=10, transform_progress=0.5)[
        0
    ].transform.offset_x_px == pytest.approx(-3)
    result = render_stack(layer, stack, 0, frame_count=2)
    assert result[5, 5, 0] == pytest.approx(4)
    assert np.all(result[:, :, 3] == 1)
    assert np.array_equal(result, render_stack(layer, stack, 0, frame_count=2))


def test_bezier_undershoot():
    shake = CameraShakeEffect(
        amplitude={"keys": [{"at": 0, "value": 0, "outgoing": {"value": -1}}, {"at": 1, "value": 0}]}
    )
    with pytest.raises(ValueError, match="amplitude"):
        pose(shake, 0.5)


@pytest.mark.parametrize(
    "bad",
    [
        {"cycles": 0},
        {"cycles": True},
        {"amplitude": -1},
        {"direction_deg": float("nan")},
        {"rotation_deg": float("inf")},
        {"decay": -1},
        {"cross_ratio": 1.01},
        {"mode": "bad"},
    ],
)
def test_bad_controls(bad):
    with pytest.raises(ValidationError):
        CameraShakeEffect(**bad)
