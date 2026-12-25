"""Check source replacement without reading media."""

import pytest

from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.effects.compositing import LayerMask, LayerMatte
from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.transform import TransformEffect
from clipflow.core.contracts.layer import VisualLayer
from clipflow.core.contracts.scalar_curve import ScalarCurve
from clipflow.picture.overlays.composition_layers import replace_layer_source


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
