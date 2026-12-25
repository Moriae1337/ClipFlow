"""Exercise the form schema passed by the actual MCP SDK to a client."""

import asyncio
from types import SimpleNamespace

import pytest

from clipflow.agent.mcp.actions import graphics as approval
from clipflow.agent.mcp.actions.graphics import Approval

pytest.importorskip("mcp")
from mcp.server.elicitation import elicit_with_validation
from mcp.types import ElicitResult


@pytest.mark.parametrize("action,value", [("cancel", None)])
def test_approval_wire_schema_and_decisions(action, value):
    async def respond(*, message, requestedSchema, related_request_id):
        assert message == "Approve one operation?"
        assert related_request_id == "run"
        assert set(requestedSchema) == {"type", "properties", "required"}
        assert requestedSchema["type"] == "object"
        assert requestedSchema["required"] == ["approve"]
        assert requestedSchema["properties"]["approve"]["type"] == "boolean"
        return ElicitResult(action=action, content={"approve": value} if action == "accept" else None)

    result = asyncio.run(elicit_with_validation(
        SimpleNamespace(elicit_form=respond), "Approve one operation?", Approval, related_request_id="run",
    ))
    assert result.action == action
    if action == "accept":
        assert result.data.approve is value


def test_missing_client_cannot_approve(monkeypatch):
    monkeypatch.setenv("CLIPFLOW_GRAPHICS_CONFIRMATION", "desktop")
    assert asyncio.run(approval.confirm_graphics(None, "Test")) == "confirmation_unavailable"
