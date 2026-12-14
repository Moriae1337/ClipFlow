"""Check local effect clocks, coverage and mixed MCP edits."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.application.editing.effect_program import EffectProgram, render_program


def plan(effects, windows, **options):
    return EffectProgram(
        frames=5,
        rate=dict(numerator=30000, denominator=1001),
        steps=[dict(effects=effects, windows=windows, **options)],
    )


def test_half_open_masked_alpha_and_boundary():
    a = np.full((8, 10, 4), 0.4, np.float32)
    program = plan(
        [dict(kind="opacity", value=0)], [dict(index=0, start=2, end=3, mix=0.5, mask=dict(shape="linear"))]
    )
    for frame in (0, 1, 3, 4):
        np.testing.assert_array_equal(render_program(a, program, frame), a)
    b = render_program(a, program, 2)
    np.testing.assert_array_equal(b[:, :5], a[:, :5] * 0.5)
    np.testing.assert_array_equal(b[:, 5:], a[:, 5:])


def test_local_shutter_and_map_clock():
    a = np.random.default_rng(45).random((12, 18, 4), dtype=np.float32)
    a[..., 3] = 1
    effect = dict(kind="transform", offset_x=dict(keys=[dict(at=0, value=0), dict(at=1, value=0.25)]))
    shutter = dict(samples=3, shutter_degrees=180)
    scoped = plan([effect], [dict(index=0, start=2, end=5)], motion_blur=shutter)
    reference = EffectProgram(frames=3, steps=[dict(effects=[effect], motion_blur=shutter)])
    for i in range(3):
        np.testing.assert_array_equal(render_program(a, scoped, i + 2), render_program(a, reference, i))
    reads = []

    class Reader:
        def read(self, scope, op, frame):
            reads.append((frame, op.start_frame))
            return np.full((12, 18, 4), 128, np.uint8)

    mapped = plan(
        [dict(kind="displacement_map", asset_path="m.mov", start_frame=3)], [dict(index=0, start=2, end=4)]
    )
    for i in range(5):
        render_program(a, mapped, i, maps=Reader())
    assert reads == [(0, 3), (1, 3)]


def test_window_validation():
    for windows in [
        [dict(index=1)],
        [dict(index=0)] * 2,
        [dict(index=0, start=4, end=4)],
        [dict(index=0, end=6)],
    ]:
        with pytest.raises(ValueError):
            plan([dict(kind="flash")], windows)


def test_program_edits(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    (tmp_path / "in.mp4").touch()
    server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))

    async def run():
        async def call(name, **args):
            return (await server.call_tool(name, args))[1]

        program = dict(
            frames=5, steps=[dict(effects=[dict(kind="wave_warp")]), dict(kind="invert", id="hit")]
        )
        first = await call("save_effect_program", plan=dict(video="in.mp4", program=program))
        ref = dict(path=first["path"], revision=first["revision"])
        node = "stack:0:0"
        changes = [
            dict(id=node, op="update", fields=dict(start=1, end=5, params=dict(amplitude=0))),
            dict(id=node, op="key", key=dict(parameter="amplitude", frame=2, value=0.05, ease="smooth")),
            dict(id="hit", op="update", fields=dict(enabled=False)),
        ]
        revised = await call("revise_animation", **ref, changes=changes)
        state = await call("inspect_animation", path=revised["path"], frames=[0, 1, 4])
        assert [r["active"] for r in state["samples"]] == [[], [node], [node]]
        keys = state["plan"]["program"]["steps"][0]["effects"][0]["amplitude"]["keys"]
        assert keys[1]["at"] == 0.5 and keys[1]["value"] == 0.05
        with pytest.raises(ToolError, match="Revision mismatch"):
            await call("revise_animation", path=revised["path"], revision=ref["revision"], changes=changes)
        before = set(tmp_path.rglob("*.effects.json"))
        with pytest.raises(ToolError):
            await call(
                "revise_animation",
                **ref,
                changes=[*changes, dict(id="missing", op="update", fields={"mix": 0})],
            )
        assert set(tmp_path.rglob("*.effects.json")) == before
        assert Path(first["path"]).read_bytes() != Path(revised["path"]).read_bytes()

        change = dict(op="add", id="stack:0", fields=dict(kind="opacity", value=0.5), index=0)
        ref = dict(path=revised["path"], revision=revised["revision"])
        batch = [
            change,
            dict(op="add", id="stack:0", fields=dict(copy_from=node)),
            dict(op="move", id=node, index=2),
            dict(op="update", id=node, fields=dict(mix=0.25)),
            dict(op="remove", id=node),
        ]
        result = await call("revise_animation", **ref, changes=batch)
        loaded = await call("inspect_animation", path=result["path"], frames=[0, 1])
        group = loaded["plan"]["program"]["steps"][0]
        assert [e["kind"] for e in group["effects"]] == ["opacity", "wave_warp"]
        assert group["effects"][1]["amplitude"]["keys"] == keys
        assert group["windows"] == [dict(state["plan"]["program"]["steps"][0]["windows"][0], index=1)]
        before = set(tmp_path.rglob("*.effects.json"))
        for invalid in [batch + [batch[-1]], [dict(change, index=2)]]:
            with pytest.raises(ToolError):
                await call("revise_animation", **ref, changes=invalid)
        assert set(tmp_path.rglob("*.effects.json")) == before

    anyio.run(run)
