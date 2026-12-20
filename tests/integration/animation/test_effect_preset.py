"""Exercise editable transfers through the workspace boundary."""

from pathlib import Path
from types import SimpleNamespace

import pytest


def test_effect_preset(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).touch()

    async def run():
        async def call(tool, **args):
            return (await server.call_tool(tool, args))[1]

        def ref(item):
            return dict(path=item["path"], revision=item["revision"])

        steps = [
            dict(effects=[dict(kind="opacity", value=0.5)], windows=[dict(index=0, start=2, end=3)]),
            dict(kind="flash", id="hit", start=2, end=3),
        ]
        source = await call(
            "save_effect_program", plan=dict(video="a.mp4", program=dict(frames=3, steps=steps))
        )
        preset = await call("save_effect_preset", **ref(source), name="Hit")
        assert preset["duplicate_check"]["compared"] >= 138
        assert b"a.mp4" not in Path(preset["path"]).read_bytes()
        (tmp_path / "a.mp4").unlink()
        rate = dict(numerator=30000, denominator=1001)
        dest = await call(
            "save_effect_program",
            plan=dict(video="b.mp4", source_start=0.3, program=dict(frames=7, rate=rate)),
        )
        args = dict(preset=preset["path"], preset_revision=preset["revision"], start=5, frames=2, prefix="b_")
        result = await call("apply_effect_preset", **ref(dest), **args)
        state = await call("inspect_animation", path=result["path"], frames=[4, 5, 6])
        assert [s["active"] for s in state["samples"]] == [[], [], ["stack:0:0", "b_hit"]]
        assert state["plan"]["program"]["rate"] == rate and state["plan"]["source_start"] == 0.3
        builtins = (await call("animation_catalog"))["unified"]["builtin_presets"]
        for name in ("builtin:digital_glitch", "builtin:bad_tv"):
            request = dict(args, preset=name, preset_revision=builtins[name])
            applied = await call("apply_effect_preset", **ref(dest), **request)
            sample = await call("inspect_animation", path=applied["path"], frames=[4, 5])
            assert sample["samples"][0]["active"] == []
            assert sample["samples"][1]["active"][0] == "stack:0:0"
            with pytest.raises(ToolError, match="revision mismatch"):
                await call("apply_effect_preset", **ref(dest), **dict(request, preset_revision="bad"))
        before = set(tmp_path.rglob("*.effects.json"))
        for invalid in (
            args,
            dict(args, preset_revision="bad", prefix="a_"),
            dict(args, start=6, prefix="a_"),
        ):
            with pytest.raises(ToolError):
                await call("apply_effect_preset", **ref(result), **invalid)
        assert set(tmp_path.rglob("*.effects.json")) == before

    anyio.run(run)


def test_map_bundle(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))
    (tmp_path / "clip.mp4").touch()
    source = tmp_path / "field.png"
    source.write_bytes(b"opaque test bytes")

    async def run():
        async def call(tool, **args):
            return (await server.call_tool(tool, args))[1]

        def ref(item):
            return dict(path=item["path"], revision=item["revision"])

        op = dict(kind="displacement_map", asset_path="field.png")
        plan = dict(video="clip.mp4", program=dict(frames=3, steps=[dict(effects=[op, op])]))
        src = await call("save_effect_program", plan=plan)
        with pytest.raises(ToolError, match="include_maps"):
            await call("save_effect_preset", **ref(src), name="Transfer")
        saved = await call("save_effect_preset", **ref(src), name="Transfer", include_maps=True)
        assert saved["duplicate_check"]["status"] == "unavailable"
        source.unlink()
        folder = Path(saved["path"]).parent
        (asset,) = folder.glob("*.png")
        dest = await call("save_effect_program", plan=dict(video="clip.mp4", program=dict(frames=3)))
        args = dict(**ref(dest), preset=saved["path"], preset_revision=saved["revision"], start=0, frames=3)
        result = await call("apply_effect_preset", **args)
        state = await call("inspect_animation", path=result["path"])
        for op in state["plan"]["program"]["steps"][0]["effects"]:
            assert tmp_path / op["asset_path"] == asset
        asset.write_bytes(b"changed")
        with pytest.raises(ToolError, match="modified"):
            await call("apply_effect_preset", **args)

    anyio.run(run)
