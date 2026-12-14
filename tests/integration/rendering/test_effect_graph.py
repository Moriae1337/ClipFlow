"""Check fan-out, compositing order and the shared sample clock."""

import numpy as np
import pytest

from clipflow.application.editing.effect_program import EffectProgram, render_program
from clipflow.contracts.effect_stack import EffectStack
from clipflow.rendering.compositor import composite_frame
from clipflow.rendering.stack_cpu import render_stack


def graph(*nodes):
    return EffectStack(effects=[dict(kind="effect_graph", nodes=nodes)])


def op(name, effect, source="input"):
    return dict(kind="apply", id=name, source=source, effect=effect)


def test_fanout_preserves_input_and_matches_manual_screen():
    a = np.random.default_rng(134).random((9, 15, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    original = a.copy()
    split = dict(kind="rgb_split", params=dict(offset_x=0.1))
    stack = graph(
        op("base", dict(kind="opacity", value=0.7)),
        op("fringe", split, "base"),
        dict(kind="merge", id="out", background="base", foreground="fringe", blend_mode="screen", opacity=0.5),
    )
    base = a * 0.7
    branch = render_stack(base, EffectStack(effects=[split]), 0, frame_count=1)
    expected = composite_frame([base, branch * 0.5], blend_mode="screen")
    actual = render_stack(a, EffectStack.model_validate_json(stack.model_dump_json()), 0, frame_count=1)
    np.testing.assert_array_equal(a, original)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_shutter_and_animated_merge_opacity():
    a = np.ones((7, 11, 4), np.float32)
    a[..., 0] = np.linspace(0, 1, 11)
    ramp = dict(keys=[dict(at=0, value=0), dict(at=1, value=1)])
    move = dict(kind="motion_tile", transform=dict(offset_x=ramp))
    blur = dict(samples=4)
    branch = graph(
        op("moved", move),
        dict(kind="merge", id="out", background="input", foreground="moved", opacity=ramp),
    )
    stack = EffectStack(effects=branch.effects, motion_blur=blur)
    np.testing.assert_array_equal(render_stack(a, stack, 0, frame_count=2), a)
    moved = render_stack(a, EffectStack(effects=[move], motion_blur=blur), 1, frame_count=2)
    np.testing.assert_allclose(render_stack(a, stack, 1, frame_count=2), (a + moved) / 2, atol=1e-6)


def test_controller_mapping_and_round_trip():
    keys = [dict(at=0, value=0, outgoing=dict(value=0, influence=60)), dict(at=1, value=1)]
    nodes = [
        op("move", dict(kind="motion_tile")),
        dict(kind="merge", id="out", background="input", foreground="move"),
    ]
    links = [
        dict(node="move", parameter="transform.scale", controller="hit", offset=1, scale=0.4),
        dict(node="out", parameter="opacity", controller="hit", offset=1, scale=-1),
    ]
    source = dict(kind="effect_graph", nodes=nodes, controllers={"hit": dict(keys=keys)}, links=links)
    stack = EffectStack(effects=[source])
    edited = EffectStack.model_validate_json(stack.model_dump_json()).effects[0]
    move, merge = edited.resolved_nodes()
    value = edited.controllers["hit"].value_at(0.35)
    assert move.effect.transform.scale.value_at(0.35) == pytest.approx(1 + 0.4 * value)
    assert merge.opacity.value_at(0.35) == pytest.approx(1 - value)
    assert edited.nodes[0].effect.transform.scale == 1
    with pytest.raises(ValueError, match="Duplicate parameter"):
        EffectStack(effects=[dict(source, links=links + links)])
    with pytest.raises(ValueError, match="independent curve"):
        EffectStack(effects=[dict(source, nodes=[nodes[0], dict(nodes[1], opacity=dict(keys=keys))])])


def test_invalid_graph_dependencies():
    first = op("a", dict(kind="blur"))
    with pytest.raises(ValueError, match="earlier"):
        graph(op("x", dict(kind="blur"), "x"))
    with pytest.raises(ValueError, match="Duplicate"):
        graph(first, first)
    with pytest.raises(ValueError, match="contribute"):
        graph(first, op("b", dict(kind="glow")))
    with pytest.raises(ValueError, match="procedural"):
        graph(op("x", dict(kind="displacement_map", asset_path="missing.png")))


def test_expression_clocks_bounds_and_render():
    link = dict(node="fade", controller="s", parameter="value")
    nodes = [op("tile", dict(kind="motion_tile")), op("fade", dict(kind="opacity"), "tile")]

    def build(tokens):
        return EffectStack(effects=[dict(
            kind="effect_graph", controllers={"s": 0.5}, nodes=nodes,
            links=[dict(link, expression=tokens), dict(
                link, node="tile", parameter="transform.offset_x",
                expression=["x", "t", "sin_turns", "*"],
            )],
        )])

    stack = build(["x", 1, "t", "-", "*"])
    tile, fade = stack.effects[0].resolved_nodes(0.5, 0.25)
    assert tile.effect.transform.offset_x == pytest.approx(0.5)
    assert fade.effect.value == 0.25
    image = np.ones((4, 6, 4), dtype=np.float32)
    for frame, count, expected in [(0, 1, 0.5), (1, 2, 0.25)]:
        np.testing.assert_allclose(render_stack(image.copy(), stack, frame, frame_count=count), expected)
    for bad in (["x", "+"], ["x", "x"], ["t", "sin_turns"], ["eval"], [1e308, 2, "*"], ["x"] * 33):
        with pytest.raises(ValueError):
            build(bad)


def test_seeded_wiggle_preserves_shake_channels_and_target_clocks():
    def build(token):
        return EffectStack(effects=[dict(
            kind="effect_graph", controllers={"s": 0.5},
            nodes=[op("tile", dict(kind="motion_tile")), op("fade", dict(kind="opacity"), "tile")],
            links=[dict(controller="s", node=node, parameter=key, offset=0.5,
                        expression=["x", "t", 2, "*", token, "*"])
                   for node, key in [("tile", "transform.offset_x"), ("fade", "value")]],
        )])

    token = dict(op="noise", seed=7, channel=2)
    stack = build(token)
    restored = EffectStack.model_validate_json(stack.model_dump_json())
    shake = graph(op("ref", dict(kind="camera_shake", seed=7, cycles=2, decay=0, rotation_deg=1)))
    ref = shake.effects[0].nodes[0].effect
    for t in (0.75, 0.0, 0.25, 0.75):
        tile, fade = restored.effects[0].resolved_nodes(t, 0.5)
        assert tile.effect.transform.offset_x == 0.5 + 0.5 * ref.sample(0.5, width=8, height=8).transform.rotation_deg
        assert fade.effect.value == 0.5 + 0.5 * ref.sample(t, width=8, height=8).transform.rotation_deg
    for bad in (dict(seed=True), dict(seed=-1), dict(channel=3), dict(op="script")):
        with pytest.raises(ValueError):
            build({**token, **bad})


def test_link_offsets_use_local_frames_and_shift_both_expression_inputs():
    curve = dict(keys=[dict(at=0, value=0), dict(at=1, value=1)])
    stack = EffectStack(effects=[dict(
        kind="effect_graph", controllers={"s": curve},
        nodes=[op("tile", dict(kind="motion_tile")), op("fade", dict(kind="opacity"), "tile")],
        links=[
            dict(controller="s", node="tile", parameter="transform.offset_x", offset_frames=-1),
            dict(controller="s", node="fade", parameter="value", offset_frames=1, expression=["x", "t", "*"]),
        ],
    )])
    graph_op = stack.effects[0]
    tile, fade = graph_op.resolved_nodes(0.5, 0.375, frame_count=4)
    assert tile.effect.transform.offset_x == 0.625
    assert fade.effect.value == 0.0625
    assert graph_op.resolved_nodes(0.75, frame_count=4)[0].effect.transform.offset_x == 0.75
    with pytest.raises(ValueError, match="frame count"):
        graph_op.resolved_nodes()
    image = np.ones((4, 6, 4), dtype=np.float32)
    for frame, count, expected in [(0, 1, 0), (3, 4, 0.25)]:
        np.testing.assert_allclose(render_stack(image.copy(), stack, frame, frame_count=count), expected)

    program = EffectProgram(
        frames=8, rate=dict(numerator=30000, denominator=1001),
        steps=[dict(effects=[graph_op], windows=[dict(index=0, start=2, end=6)])],
    )
    for frame, expected in [(1, 1), (2, 0), (5, 0.25), (6, 1)]:
        np.testing.assert_allclose(render_program(image.copy(), program, frame), expected)
