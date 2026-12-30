"""Keep the public tools small and usable from a script."""

import asyncio

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from clipflow.agent.mcp.server import create_server
from clipflow.sdk import editing_session


def test_server_exposes_only_current_tools():
    server = create_server(None)
    assert {tool.name for tool in asyncio.run(server.list_tools())} == {
        "prepare_audio", "edit_visuals", "review_edit", "search_online",
    }
    assert "edit_tools" not in server.instructions
    assert len(server.instructions) < 650
    for name in ("inspect_scene", "mix_audio", "design_graphics", "design_sound", "export_edit", "explore_motion"):
        with pytest.raises(ToolError, match="Unknown tool"):
            asyncio.run(server.call_tool(name, {}))


def test_removed_operations_are_unavailable():
    server = create_server(None)
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert {"inspect_scene", "inspect_media"}.isdisjoint(tools)
    fields = tools["review_edit"].inputSchema["properties"]
    assert set(fields) == {"action", "options"}
    assert fields["action"]["const"] == "workflow"
    for action in ("frames", "sync", "difference", "listen", "measure", "compare", "record", "memory"):
        with pytest.raises(ToolError):
            asyncio.run(server.call_tool("review_edit", {"action": action, "options": {}}))
    for group, retired in {
        "edit_visuals": ("save_graphics", "overlay_source", "overlays", "overlay", "import",
                         "publish_recipe", "save_component", "publish_component", "pixel_code",
                         "color", "mask", "masks", "index_assets", "save_recipe", "recipe", "save_style", "audition"),
        "search_online": ("openverse",),
        "prepare_audio": ("compare", "revise", "voices", "measure"),
    }.items():
        for action in retired:
            with pytest.raises(ToolError, match="Unknown|Input should be"):
                asyncio.run(server.call_tool(group, {"action": action, "options": {}}))


def test_catalog_through_stdio(tmp_path):
    async def run():
        async with editing_session(tmp_path, timeout=90) as session:
            reply = await session.call_tool("edit_visuals", {
                "action": "catalog", "options": dict(intent="flash", limit=1, fast=True),
            })
            assert not reply.isError and any(part.type == "image" for part in reply.content)
            assert (await session.call_tool("export_edit", {})).isError

    asyncio.run(run())
