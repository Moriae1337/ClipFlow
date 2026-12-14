"""Check output placement and editable layer serialization without media."""

import pytest
from pydantic import ValidationError

from clipflow.contracts.effect_stack import EffectStack, TransformEffect
from clipflow.contracts.layer import LayerMask, VisualLayer
from clipflow.contracts.layer_effects import Opacity
from clipflow.contracts.scalar_curve import ScalarCurve


def test_single_frame_defaults_and_disabled_layer():
    layer = VisualLayer(id="title", source_id="card", duration_frames=1)
    assert [i for i in (-1, 0, 1) if layer.is_active(i)] == [0]
    assert not layer.model_copy(update={"enabled": False}).is_active(0)
    assert layer.opacity.sample(0) == 1 and layer.effects.effects == ()
    assert layer.source_start_seconds == 0 and layer.mask is None
    assert LayerMask(mask_id="subject").version is None


def test_layer_round_trip_preserves_output_range_and_animated_controls():
    curve = ScalarCurve(keys=({"at": 0, "value": 0}, {"at": 1, "value": 1}))
    opacity = Opacity(value=curve)
    effects = EffectStack(effects=(TransformEffect(offset_x=curve),))
    layer = VisualLayer(
        id="foreground",
        source_id="object_video",
        start_frame=60,
        duration_frames=120,
        source_start_seconds=3.5, source_end_seconds=5.0, speed=0.5, reverse=True, loop=True,
        opacity=opacity,
        effects=effects,
        mask=LayerMask(mask_id="subject", version=2, invert=True),
    )
    restored = VisualLayer.model_validate_json(layer.model_dump_json())
    assert restored == layer
    assert [i for i in range(181) if restored.is_active(i)] == list(range(60, 180))
    assert restored.opacity.sample(0.5) == opacity.sample(0.5)
    assert restored.effects.sample(0.5, width=80, height=60) == effects.sample(0.5, width=80, height=60)


@pytest.mark.parametrize(
    "change",
    [
        {"source_id": " "},
        {"start_frame": -1},
        {"duration_frames": 0},
        {"duration_frames": True},
        {"source_start_seconds": -1},
        {"speed": 0},
        {"source_start_seconds": 2, "source_end_seconds": 2},
        {"source_start_seconds": float("inf")},
        {"mask": {"mask_id": "m", "version": 0}},
        {"mask": {"mask_id": "m", "invert": 1}},
    ],
)
def test_invalid_layer(change):
    with pytest.raises(ValidationError):
        VisualLayer.model_validate({"id": "a", "source_id": "v", "duration_frames": 1, **change})
