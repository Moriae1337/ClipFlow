"""Compare optimized grades to the full premultiplied compositor."""

import numpy as np
import pytest

from clipflow.contracts.composition import Composition
from clipflow.rendering.composition_renderer import grade_opaque_base, render_composition_frame, rgb24_lookup
from clipflow.rendering.overlay_sources import layer_processor


def test_rgb24_table_preserves_rounding_and_skips_masked_frames():
    plan = Composition(
        id="sequence", width=1280, height=720, fps_num=24, duration_frames=160,
        layers=[
            dict(id="base", source_id="base.mp4", duration_frames=160),
            dict(id="contrast", source_id="@adjustment", duration_frames=160, adjustment=True,
                 grade={"exposure": -0.045, "contrast": 1.055, "saturation": 1.065}),
            dict(id="mask", source_id="@adjustment", start_frame=50, duration_frames=5,
                 adjustment=True, grade={"saturation": 0.8}, mask={"mask_id": "subject"}),
        ],
    )
    assert rgb24_lookup(plan, 0, 10) is None
    assert rgb24_lookup(plan, 50, 100) is None
    lookup = rgb24_lookup(plan, 2, 158)
    rgb = np.random.default_rng(19).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    expected = grade_opaque_base(rgb.astype(np.float32) / 255, plan, 2)
    encoded = np.rint(expected * 255).clip(0, 255).astype(np.uint8).tobytes()
    assert lookup(rgb.tobytes(), 47) == encoded
    assert lookup(rgb.tobytes(), 48) is None
    assert lookup(rgb.tobytes(), 53) == encoded


@pytest.mark.parametrize("grade", [
    {"exposure": -0.045, "contrast": 1.055, "saturation": 1.065},
    {"curves": {"red": [[0, 0], [0.5, 0.8], [1, 1]]}},
    {"saturation": 0.8, "curves": {"master": [[0, 0], [0.4, 0.5], [1, 1]]}},
])
def test_opaque_grade_matches_general_compositor(grade):
    plan = Composition(
        id="shot", width=73, height=49, fps_num=24, duration_frames=6,
        layers=[
            dict(id="base", source_id="base.mp4", duration_frames=6),
            dict(id="contrast", source_id="@adjustment", start_frame=2, duration_frames=4,
                 adjustment=True, grade=grade),
            dict(id="shadow", source_id="@adjustment", start_frame=4, duration_frames=2,
                 adjustment=True, grade=grade, mask={"mask_id": "subject"}),
        ],
    )
    rgb = np.random.default_rng(42).random((49, 73, 3), dtype=np.float32)
    original = rgb.copy()
    rgba = np.concatenate((rgb, np.ones_like(rgb[..., :1])), axis=2)
    expected = render_composition_frame(plan, 2, lambda *_: rgba)[..., :3]
    with layer_processor(plan, {}, 2, 2) as (process, _):
        np.testing.assert_array_equal(process(rgb, 0), expected)
    np.testing.assert_array_equal(rgb, original)
    assert grade_opaque_base(rgb, plan, 2) is not None
    assert grade_opaque_base(rgb, plan, 1) is None
    assert grade_opaque_base(rgb, plan, 4) is None
    for field in ({"opacity": {"value": 0.8}}, {"mask": {"mask_id": "subject"}}):
        data = plan.model_dump(mode="json")
        data["layers"][1].update(field)
        assert grade_opaque_base(rgb, Composition.model_validate(data), 2) is None
