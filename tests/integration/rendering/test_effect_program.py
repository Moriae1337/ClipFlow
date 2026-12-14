"""Exercise a mixed frame clock and the joined effect catalog."""

import numpy as np
import pytest

from clipflow.animation.model import Animation, catalog
from clipflow.application.editing.effect_catalog import unified_catalog
from clipflow.application.editing.effect_program import EffectProgram, render_program
from clipflow.contracts.effect_stack import EffectStack
from clipflow.rendering.animation import apply_animation


def test_catalog_formats():
    rows = unified_catalog()["effects"]
    stack = EffectStack.model_json_schema()["properties"]["effects"]["items"]["discriminator"]["mapping"]
    assert set(rows) == set(catalog()) | set(stack)
    assert rows["blur"]["animation"]["params"]["sigma"]["default"] == 0.01
    assert rows["blur"]["stack"]["defaults"]["sigma"] == 0
    assert "animation" not in rows["mesh_warp"]
    assert "stack" not in rows["invert"]


def test_mixed_program_order_alpha_and_gate():
    a = np.random.default_rng(43).random((9, 13, 4), dtype=np.float32)
    a[..., 3] = 1
    steps = [
        dict(id="hit", kind="invert", start=1, end=2),
        dict(effects=[dict(kind="mirror"), dict(kind="opacity", value=0.5)]),
    ]
    program = EffectProgram(steps=steps, frames=3, rate=dict(numerator=30000, denominator=1001))
    program = EffectProgram.model_validate_json(program.model_dump_json())
    for frame in range(3):
        expected = a.copy()
        if frame == 1:
            expected[..., :3] = 1 - expected[..., :3]
        expected[:, 7:] = expected[:, 5::-1]
        np.testing.assert_allclose(render_program(a, program, frame), expected * 0.5, atol=1e-6)
    with pytest.raises(ValueError):
        EffectProgram(steps=steps, frames=1)


def test_animation_adapter():
    a = np.random.default_rng(7).random((9, 13, 4), dtype=np.float32)
    a[..., 3] = 1
    plan = Animation(
        video="a.mp4",
        frames=1,
        effects=[
            dict(id="t", kind="transform", params=dict(rotation_deg=12)),
            dict(id="b", kind="blur", mask=dict(shape="linear", angle_deg=135)),
        ],
    )
    actual = render_program(a, EffectProgram.from_animation(plan), 0)
    np.testing.assert_array_equal(actual[..., :3], apply_animation(a[..., :3], plan, 0))


def test_program_compound_blur_uses_straight_rgb_luma():
    image = np.zeros((21, 21, 4), np.float32)
    image[..., 3] = 0.5
    image[10, 10, :3] = 0.5
    plan = EffectProgram(frames=1, steps=[dict(effects=[dict(kind="compound_blur", max_sigma=0.05)])])
    out = render_program(image, plan, 0)
    assert 0 < out[10, 10, 1] < 0.5
    np.testing.assert_allclose(out[..., 3], 0.5)
