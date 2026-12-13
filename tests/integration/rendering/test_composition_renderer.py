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
