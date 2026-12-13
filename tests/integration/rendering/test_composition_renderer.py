"""Exercise layer clocks and premultiplied source-over with tiny RGBA inputs."""

from unittest.mock import Mock

import numpy as np
import pytest

from clipflow.contracts.composition import Composition
from clipflow.contracts.layer import LayerMask, VisualLayer
from clipflow.rendering.composition_renderer import render_composition_frame


def scene(*layers):
    return Composition(
        id="test", width=1, height=1, fps_num=30000, fps_den=1001, duration_frames=4, layers=layers
    )


def pixel(*rgba):
    return np.array([[rgba]], np.float32)


def test_mask_space_moves_corrected_alpha_and_despill_protection_before_canvas_matte():
    layer = VisualLayer(
        id="subject",
        source_id="v",
        start_frame=1,
        duration_frames=2,
        mask={"mask_id": "shape"},
        include_mask={"mask_id": "add"},
        exclude_mask={"mask_id": "cut"},
        despill={"scope": "global", "protection_mask": {"mask_id": "safe"}},
        track_matte={"layer_id": "gate"},
        effects={"effects": [{"kind": "transform", "offset_x": 0.25, "scale": 2}]},
        opacity={"value": 0.5},
    )
    gate = VisualLayer(id="gate", source_id="m", duration_frames=4, matte_only=True)
    plan = Composition(
        id="test", width=4, height=1, fps_num=30000, fps_den=1001, duration_frames=4, layers=(layer, gate)
    )
    assert "mask_space" not in plan.model_dump_json()
    source = np.tile(pixel(0, 1, 0, 1), (1, 4, 1))
    matte = source.copy()
    matte[:, -1] = 0
    masks = {"shape": [0, 0, 1, 0], "add": [0, 0.75, 0, 0], "cut": [0, 0.25, 0, 0], "safe": [0, 1, 0, 0]}

    def read_mask(ref, frame):
        assert frame in (1, 2)
        return np.array([masks[ref.mask_id]], np.float32)

    def transform(image, stack, frame, *, frame_count):
        assert frame_count == 2 and frame in (0, 1)
        return image[:, [0, 1, 1, 2]]

    def read(item, _):
        return source if item.id == "subject" else matte

    moved = plan.model_copy(update={"layers": (layer.model_copy(update={"mask_space": "layer"}), gate)})
    moved = Composition.model_validate_json(moved.model_dump_json())
    for frame in (1, 2):
        canvas = render_composition_frame(plan, frame, read, read_mask, render_stack=transform)
        local = render_composition_frame(moved, frame, read, read_mask, render_stack=transform)
        np.testing.assert_array_equal(canvas[0, :, 3], [0, 0.25, 0.5, 0])
        np.testing.assert_array_equal(canvas[0, :, 1], [0, 0.25, 0, 0])
        np.testing.assert_array_equal(local[0, :, 3], [0, 0.25, 0.25, 0])
        np.testing.assert_array_equal(local[0, :, 1], [0, 0.25, 0.25, 0])


def test_despill_respects_object_and_matte_edges_before_fade():
    layer = VisualLayer(
        id="subject",
        source_id="v",
        start_frame=1,
        duration_frames=3,
        mask=LayerMask(mask_id="shape"),
        track_matte={"layer_id": "gate"},
        opacity={"value": {"keys": [{"at": 0, "value": 1}, {"at": 1, "value": 0}]}},
        despill={
            "edge_width_px": 1,
            "strength": {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 1}]},
            "protection_mask": {"mask_id": "safe", "version": 2, "invert": True},
        },
    )
    gate = VisualLayer(id="gate", source_id="m", duration_frames=4, matte_only=True)
    plan = Composition(id="test", width=7, height=1, fps_num=30, duration_frames=4, layers=(layer, gate))
    plan = Composition.model_validate_json(plan.model_dump_json())
    source = np.tile(pixel(0, 1, 0, 1), (1, 7, 1))
    matte = source.copy()
    matte[:, -1] = 0

    def read(item, _):
        return source if item.id == "subject" else matte

    def masks(ref, frame):
        if ref.mask_id == "shape":
            return np.array([[0, 255, 255, 255, 255, 255, 255]], np.uint8)
        assert ref.version == 2 and frame == 2
        return np.array([[255, 0, 255, 255, 255, 255, 255]], np.uint8)

    first = render_composition_frame(plan, 1, read, masks)
    np.testing.assert_array_equal(first[0, :, 1], [0, 1, 1, 1, 1, 1, 0])
    result = render_composition_frame(plan, 2, read, masks)
    np.testing.assert_allclose(result[0, :, 1], [0, 2 / 3, 2 / 3, 2 / 3, 2 / 3, 4 / 9, 0])
    plain = plan.model_copy(update={"layers": (layer.model_copy(update={"despill": None}), gate)})
    assert "despill" not in plain.model_dump_json()
    np.testing.assert_array_equal(result[..., 3], render_composition_frame(plain, 2, read, masks)[..., 3])


def test_layer_corrections_precede_despill_opacity_and_matte():
    layer = VisualLayer(
        id="subject",
        source_id="v",
        start_frame=2,
        duration_frames=1,
        mask={"mask_id": "base"},
        include_mask={"mask_id": "prop", "version": 3, "invert": True},
        exclude_mask={"mask_id": "remove"},
        despill={},
        opacity={"value": 0.5},
        track_matte={"layer_id": "gate"},
    )
    gate = VisualLayer(id="gate", source_id="g", duration_frames=4, matte_only=True)
    plan = Composition.model_validate_json(scene(layer, gate).model_dump_json())

    def masks(ref, frame):
        assert frame == 2
        if ref.mask_id == "prop":
            assert ref.version == 3
        return np.array([[{"base": 0.25, "prop": 0.25, "remove": 0.125}[ref.mask_id]]], np.float32)

    def read(item, _):
        return pixel(0, 1, 0, 1) if item.id == "subject" else pixel(0, 0, 0, 0.5)

    result = render_composition_frame(plan, 2, read, masks)
    np.testing.assert_array_equal(result, pixel(0, 0, 0, 0.625 * 0.5 * 0.5))


def test_corrections_without_primary_mask_preserve_source_alpha():
    layer = VisualLayer(
        id="v",
        source_id="v",
        duration_frames=2,
        include_mask={"mask_id": "add"},
        exclude_mask={"mask_id": "cut", "invert": True},
    )
    plan = scene(layer)
    source = pixel(0.5, 0, 0, 0.5)

    def masks(ref, frame):
        if ref.mask_id == "add":
            return np.array([[255]], np.uint8)
        return None if frame == 0 else np.array([[0]], np.uint8)

    np.testing.assert_array_equal(render_composition_frame(plan, 0, lambda *_: source, masks), source)
    np.testing.assert_array_equal(
        render_composition_frame(plan, 1, lambda *_: source, masks), pixel(0, 0, 0, 0)
    )
    legacy = scene(VisualLayer(id="v", source_id="v", duration_frames=2)).model_dump_json()
    assert "include_mask" not in legacy and "exclude_mask" not in legacy


def test_order_local_time_and_no_inactive_reads():
    base = VisualLayer(id="base", source_id="a", duration_frames=4)
    overlay = VisualLayer(
        id="middle",
        source_id="b",
        start_frame=1,
        duration_frames=2,
        source_start_seconds=3.5,
        opacity={"value": {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 1}]}},
    )
    top = VisualLayer(id="top", source_id="c", start_frame=2, duration_frames=1)
    hidden = base.model_copy(update={"id": "hidden", "enabled": False})
    inputs = {"a": pixel(1, 0, 0, 1), "b": pixel(0, 0.5, 0, 0.5), "c": pixel(0, 0, 0.5, 0.5)}
    for source in inputs.values():
        source.setflags(write=False)
    read = Mock(side_effect=lambda layer, local: inputs[layer.source_id])
    plan = scene(base, overlay, top, hidden)
    result = render_composition_frame(plan, 2, read)
    assert [call.args for call in read.call_args_list] == [(base, 2), (overlay, 1), (top, 0)]
    np.testing.assert_array_equal(result, pixel(0.375, 0.125, 0.5, 1))
    np.testing.assert_array_equal(
        render_composition_frame(scene(base, top, overlay), 2, read), pixel(0.375, 0.25, 0.375, 1)
    )
    read.reset_mock()
    np.testing.assert_array_equal(render_composition_frame(plan, 3, read), inputs["a"])
    read.assert_called_once_with(base, 3)


def test_mask_on_output_clock_and_effect_on_layer_clock():
    ref = LayerMask(mask_id="car", version=2, invert=True)
    layer = VisualLayer(
        id="car",
        source_id="v",
        start_frame=1,
        duration_frames=3,
        mask=ref,
        opacity={"value": 0.5},
        effects={"effects": [{"kind": "opacity", "value": 0.5}]},
    )

    def process(image, stack, local, *, frame_count):
        assert (local, frame_count) == (1, 3)
        return image * stack.effects[0].sample(local / frame_count)

    read = Mock(return_value=pixel(0.5, 0, 0, 0.5))
    mask = Mock(return_value=np.array([[51]], np.uint8))
    result = render_composition_frame(scene(layer), 2, read, mask, render_stack=process)
    mask.assert_called_once_with(ref, 2)
    np.testing.assert_allclose(result, pixel(0.1, 0, 0, 0.1))
    mask.return_value = None
    read.reset_mock()
    for plan in (scene(layer), scene()):
        np.testing.assert_array_equal(render_composition_frame(plan, 2, read, mask), pixel(0, 0, 0, 0))
    read.assert_not_called()


def test_missing_or_bad_inputs_cannot_be_silently_bypassed():
    layer = VisualLayer(
        id="subject",
        source_id="v",
        duration_frames=1,
        mask=LayerMask(mask_id="body"),
        effects={"effects": [{"kind": "opacity", "value": 0.5}]},
    )
    plan = scene(layer)
    read = Mock(return_value=pixel(0, 0, 0, 1))
    with pytest.raises(ValueError, match="mask reader"):
        render_composition_frame(plan, 0, read)
    with pytest.raises(ValueError, match="coverage"):
        render_composition_frame(plan, 0, read, lambda *_: np.array([[np.nan]], np.float32))
    with pytest.raises(ValueError, match="stack renderer"):
        render_composition_frame(plan, 0, read, lambda *_: np.ones((1, 1), np.float32))
    read.return_value = np.ones((1, 2, 4), np.float32)
    with pytest.raises(ValueError, match="canvas"):
        render_composition_frame(plan, 0, read, lambda *_: np.ones((1, 1), np.float32))


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("normal", 0.75),
        ("screen", 0.8125),
        ("add", 1),
        ("multiply", 0.1875),
        ("overlay", 0.375),
        ("soft_light", 0.375),
        ("difference", 0.5),
        ("lighten", 0.75),
        ("darken", 0.25),
    ],
)
def test_blend_modes_on_partial_coverage(mode, expected):
    base = VisualLayer(id="base", source_id="a", duration_frames=1)
    top = VisualLayer(id="top", source_id="b", duration_frames=1, blend_mode=mode)

    def read(layer, local):
        return pixel(0.125, 0, 0, 0.5) if layer == base else pixel(0.375, 0, 0, 0.5)

    actual = render_composition_frame(scene(base, top), 0, read)
    np.testing.assert_allclose(actual, pixel(0.25 + 0.25 * expected, 0, 0, 0.75), atol=1e-6)


def test_blend_strength_animates_color_independently_of_alpha():
    bottom = VisualLayer(id="a", source_id="a", duration_frames=4)
    curve = {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": 1}]}
    mid = VisualLayer(id="b", source_id="b", duration_frames=4, blend_mode="screen", blend_strength=curve)
    top = VisualLayer(id="c", source_id="c", duration_frames=4, blend_mode="multiply")

    def read(layer, local):
        return pixel(0.5, 0, 0, 1)

    for frame, red in [(0, 0.25), (2, 0.3125)]:
        np.testing.assert_allclose(
            render_composition_frame(scene(bottom, mid, top), frame, read), pixel(red, 0, 0, 1)
        )


@pytest.mark.parametrize(
    "mode,value", [("alpha", 0.5), ("alpha_inverted", 0.5), ("luma", 0.1063), ("luma_inverted", 0.8937)]
)
def test_matte_uses_processed_source_and_consumer_clock(mode, value):
    matte = VisualLayer(
        id="m", source_id="m", start_frame=1, duration_frames=1, matte_only=True, opacity={"value": 0.5}
    )
    top = VisualLayer(
        id="top",
        source_id="v",
        duration_frames=4,
        track_matte={
            "layer_id": "m",
            "mode": mode,
            "strength": {"keys": [{"at": 0, "value": 0}, {"at": 0.5, "value": 1}, {"at": 1, "value": 1}]},
        },
    )
    plan = scene(top, matte)

    def read(layer, local):
        return pixel(1, 0, 0, 1) if layer.id == "m" else pixel(0, 0, 1, 1)

    for frame, alpha in [(0, 1), (1, 0.5 + 0.5 * value), (2, 0)]:
        np.testing.assert_allclose(
            render_composition_frame(plan, frame, read), pixel(0, 0, alpha, alpha), atol=1e-6
        )


def test_shared_nested_matte_is_sampled_once_and_does_not_draw():
    def make(name, source=None, only=False):
        return VisualLayer(
            id=name,
            source_id=name,
            duration_frames=1,
            matte_only=only,
            track_matte={"layer_id": source} if source else None,
        )

    plan = scene(make("a", "gate"), make("gate", "inner", True), make("b", "gate"), make("inner", only=True))
    reads = []

    def read(layer, local):
        reads.append(layer.id)
        return pixel(0.5, 0, 0, 0.5) if layer.matte_only else pixel(0, 1, 0, 1)

    result = render_composition_frame(plan, 0, read)
    assert sorted(reads) == ["a", "b", "gate", "inner"]
    np.testing.assert_array_equal(result, pixel(0, 0.4375, 0, 0.4375))


def test_matte_then_screen_matches_prepared_layer_merge():
    from clipflow.rendering.compositor import composite_frame

    base = VisualLayer(id="base", source_id="base", duration_frames=1)
    top = VisualLayer(
        id="top",
        source_id="top",
        duration_frames=1,
        blend_mode="screen",
        track_matte={"layer_id": "gate", "strength": 0.5},
    )
    gate = VisualLayer(id="gate", source_id="gate", duration_frames=1, matte_only=True)
    inputs = {"base": pixel(0.25, 0, 0, 1), "top": pixel(0.5, 0, 0, 0.5), "gate": pixel(0, 0, 0, 0.5)}
    for image in inputs.values():
        image.setflags(write=False)
    actual = render_composition_frame(scene(base, top, gate), 0, lambda layer, _: inputs[layer.id])
    # A half-strength matte with alpha 0.5 retains 75% of the incoming layer.
    prepared = composite_frame([inputs["base"], inputs["top"] * 0.75], blend_mode="screen")
    np.testing.assert_array_equal(actual, prepared)
    np.testing.assert_array_equal(actual, pixel(0.53125, 0, 0, 1))
