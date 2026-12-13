"""Verify layer ordering and frame boundaries without decoding media."""

from fractions import Fraction

import pytest
from pydantic import ValidationError

from clipflow.contracts.composition import Composition
from clipflow.contracts.layer import VisualLayer

CANVAS = dict(id="scene", width=1920, height=1080, fps_num=60, duration_frames=300)


def test_four_layers_keep_stack_order_across_json_reload():
    layers = (
        VisualLayer(id="background", source_id="shot", duration_frames=300),
        VisualLayer(id="text", source_id="title", start_frame=120, duration_frames=180),
        VisualLayer(
            id="subject",
            source_id="shot",
            start_frame=60,
            duration_frames=180,
            mask={"mask_id": "subject", "version": 2},
        ),
        VisualLayer(id="particles", source_id="overlay", duration_frames=300),
    )
    plan = Composition(**CANVAS, layers=layers)
    restored = Composition.model_validate_json(plan.model_dump_json())
    assert restored == plan
    assert plan.fps == 60
    expected = (
        [("background", "particles")] * 60
        + [("background", "subject", "particles")] * 60
        + [("background", "text", "subject", "particles")] * 120
        + [("background", "text", "particles")] * 60
    )
    for composition in (plan, restored):
        assert [tuple(layer.id for layer in composition.active_layers(i)) for i in range(300)] == expected


@pytest.mark.parametrize("numerator", [30000, 60000])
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


def test_invalid_placements_including_disabled_layers():
    layer = VisualLayer(id="still", source_id="card", duration_frames=300)
    hidden = layer.model_copy(update={"enabled": False})
    with pytest.raises(ValidationError, match="Duplicate layer ID"):
        Composition(**CANVAS, layers=(layer, hidden))
    with pytest.raises(ValidationError, match="beyond"):
        Composition(**CANVAS, layers=(hidden.model_copy(update={"start_frame": 1}),))


@pytest.mark.parametrize(
    "change",
    [
        {"width": 0},
        {"height": True},
        {"fps_num": -1},
        {"fps_den": 0},
        {"duration_frames": 0},
        {"version": "clipflow.composition/2"},
    ],
)
def test_invalid_canvas(change):
    with pytest.raises(ValidationError):
        Composition.model_validate(CANVAS | change)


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
