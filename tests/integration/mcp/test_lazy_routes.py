"""Regression checks for deferred MCP handlers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

from clipflow.agent.mcp.routes import RoutedActions


def test_discovery_and_audio_skip_graphics(monkeypatch):
    session = Mock()
    monkeypatch.setattr("clipflow.picture.blender.session.LiveSession", session)
    actions = RoutedActions(SimpleNamespace())

    async def check():
        async with actions.lifespan(None):
            assert "open" in (await actions.describe("design_graphics"))["actions"]
            assert "render_graphics" not in actions.pending
            audio = actions.get("listen_audio")
            assert audio is actions.get("listen_audio")

    asyncio.run(check())
    session.assert_not_called()


def test_graphics_first_shares_one_session(monkeypatch):
    session = Mock()
    monkeypatch.setattr("clipflow.picture.blender.session.LiveSession", session)
    actions = RoutedActions(SimpleNamespace(workspace="workspace"))

    async def check():
        async with actions.lifespan(None):
            assert actions.get("render_graphics")
            assert actions.get("listen_audio")
            assert actions.get("preview_graphics")

    asyncio.run(check())
    session.assert_called_once_with("workspace")
    session.return_value.close.assert_called_once_with()
