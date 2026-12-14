"""Check source replacement without reading media."""

import pytest
from pydantic import ValidationError

from clipflow.application.editing.layer_edit import replace_layer_source
from clipflow.contracts.compositing import LayerMatte
from clipflow.contracts.composition import Composition
from clipflow.contracts.effect_stack import EffectStack, TransformEffect
from clipflow.contracts.layer import VisualLayer
from clipflow.contracts.layer_mask import LayerMask
from clipflow.contracts.scalar_curve import ScalarCurve


@pytest.fixture
def scene():
    curve = ScalarCurve(keys=({"at": 0, "value": 0}, {"at": 1, "value": 1}))
    title = VisualLayer(
        id="impact_title",
        source_id="graphics/title_v1.mov",
        start_frame=5,
        duration_frames=12,
        source_start_seconds=0.25,
        source_end_seconds=1.0,
        speed=2.0,
        loop=True,
        reverse=True,
        effects=EffectStack(effects=(TransformEffect(offset_x=curve),)),
        mask=LayerMask(mask_id="subject", version=2),
        track_matte=LayerMatte(layer_id="particles"),
        blend_mode="screen",
    )
    group = VisualLayer(
        id="cinematic_group",
        source_id="@group",
        duration_frames=24,
        children=(
            VisualLayer(id="particles", source_id="particles.mov", duration_frames=24),
            title,
            VisualLayer(
                id="glow",
                source_id="glow.png",
                duration_frames=24,
                track_matte=LayerMatte(layer_id=title.id),
            ),
        ),
    )
    return Composition(
        id="scene",
        width=160,
        height=90,
        fps_num=24,
        duration_frames=24,
        layers=(
            VisualLayer(id="base", source_id="base.mp4", duration_frames=24),
            group,
            VisualLayer(id="grade", source_id="@adjustment", duration_frames=24, adjustment=True),
            VisualLayer(id="logo", source_id="logo.png", start_frame=23, duration_frames=1),
        ),
    )


def test_replace_nested_source_preserves_scene(scene):
    before = scene.model_dump(mode="json")
    updated = replace_layer_source(scene, "impact_title", "graphics/title_v2.mov")

    expected = scene.model_dump(mode="json")
    expected["layers"][1]["children"][1]["source_id"] = "graphics/title_v2.mov"
    assert updated.model_dump(mode="json") == expected
    assert scene.model_dump(mode="json") == before


def test_replace_top_level_source(scene):
    updated = replace_layer_source(scene, "logo", "new.png")
    assert updated.layers[-1].source_id == "new.png"
    assert updated.active_layers(23)[-1].id == "logo"


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("base", "base layer"),
        ("cinematic_group", "Virtual layers"),
        ("grade", "Virtual layers"),
        ("missing", "Unknown layer ID"),
    ],
)
def test_reject_invalid_target(scene, target, message):
    with pytest.raises(ValueError, match=message):
        replace_layer_source(scene, target, "new.mov")


def test_reject_empty_source(scene):
    with pytest.raises(ValidationError, match="source_id"):
        replace_layer_source(scene, "impact_title", "")
