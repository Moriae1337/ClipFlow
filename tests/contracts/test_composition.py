"""Check the composition and layer contracts."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
from pydantic import ValidationError

from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.layer import VisualLayer
from clipflow.picture.rendering.alpha_overlays import LayerMedia, check_layer

CANVAS = dict(id="scene", width=1920, height=1080, fps_num=60, duration_frames=300)


@pytest.mark.parametrize("numerator", [60000])
def test_fractional_rate_and_last_frame(numerator):
    canvas = dict(CANVAS, fps_num=numerator, fps_den=1001)
    assert Composition(**canvas).active_layers(0) == ()
    last = VisualLayer(id="last", source_id="card", start_frame=299, duration_frames=1)
    hidden = last.model_copy(update={"id": "hidden", "enabled": False})
    plan = Composition(**canvas, layers=(hidden, last))
    restored = Composition.model_validate_json(plan.model_dump_json())
    assert restored.fps == Fraction(numerator, 1001)
    assert restored.layers == (hidden, last)
    assert restored.active_layers(298) == ()
    assert restored.active_layers(299) == (last,)
    for frame in (-1, 300, True, 1.5):
        with pytest.raises(ValueError, match="frame index"):
            restored.active_layers(frame)


def test_matte_references_validate_across_the_entire_stack():
    def masked(name, source):
        return VisualLayer(id=name, source_id="x", duration_frames=1, track_matte={"layer_id": source})

    with pytest.raises(ValidationError, match="Unknown matte"):
        Composition(**CANVAS, layers=(masked("a", "missing"),))
    for graph in [(masked("a", "a"),), (masked("a", "b"), masked("b", "c"), masked("c", "a"))]:
        with pytest.raises(ValidationError, match="Cycle"):
            Composition(**CANVAS, layers=graph)


def test_layer_controls_round_trip_without_changing_plain_json():
    plain = VisualLayer(id="v", source_id="v", duration_frames=2)
    assert not {"track_matte", "matte_only", "blend_mode", "blend_strength"}.intersection(plain.model_dump())
    curve = {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 1}]}
    top = VisualLayer(
        id="t",
        source_id="v",
        duration_frames=2,
        blend_mode="screen",
        blend_strength=curve,
        track_matte={"layer_id": "v", "mode": "luma", "strength": 0.5},
    )
    plan = Composition(**CANVAS, layers=(top, plain.model_copy(update={"matte_only": True})))
    assert Composition.model_validate_json(plan.model_dump_json()) == plan
    for changes in (
        {"blend_strength": 0.2},
        {"blend_mode": "add", "blend_strength": 1.1},
        {"track_matte": {"layer_id": "v", "strength": -1}},
    ):
        with pytest.raises(ValidationError):
            VisualLayer(id="bad", source_id="x", duration_frames=2, **changes)


BASE = LayerMedia(Path("video.mp4"), (160, 90), "h264", "yuv420p", True,
                  Fraction(1, 1000), tuple(range(0, 1000, 100)), 1000)
LAYER = replace(BASE, path=Path("letters.mov"), codec="qtrle", pixel_format="argb", has_audio=False)


@pytest.mark.parametrize("scale,offset", [(1, -20)])
def test_interior_frame_shift_at_equal_mean_rate(scale, offset):
    ticks = [p * scale for p in BASE.pts]
    ticks[4] += offset
    layer = replace(LAYER, tick=BASE.tick / scale, pts=tuple(ticks), end=BASE.end * scale)
    report = check_layer(BASE, layer)
    assert report["compatible"] == report["timestamps_match"] == (offset == 0)
    if offset:
        assert report["problems"] == [f"frame 4: expected 0.400000000 s, got {0.4 + offset / 1000:.9f} s"]


@pytest.mark.parametrize("change,reason", [
        ({"has_audio": True}, "audio"),
        ({"size": (90, 160)}, "resolution"),
        ({"end": 1001}, "end:"),
    ])
def test_incompatible_layer(change, reason):
    report = check_layer(BASE, replace(LAYER, **change))
    assert not report["compatible"] and reason in report["problems"][0]


def test_quantization_and_missing_evidence():
    coarse = replace(LAYER, tick=Fraction(1, 333), pts=tuple(round(p * 333 / 1000) for p in BASE.pts), end=333)
    assert check_layer(BASE, coarse)["compatible"]
    assert check_layer(BASE, replace(LAYER, pixel_format="rgb24"))["has_alpha"] is False
    for pts in [(), (1, 1), (20, 10), (0, 1000)]:
        with pytest.raises(ValueError, match="letters.mov"):
            replace(LAYER, pts=pts)
