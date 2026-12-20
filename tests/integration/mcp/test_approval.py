"""Exercise the form schema passed by the actual MCP SDK to a client."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from clipflow.interfaces.mcp.approval import Approval
from clipflow.interfaces.mcp import approval

pytest.importorskip("mcp")
from mcp.server.elicitation import elicit_with_validation
from mcp.types import ElicitResult


@pytest.mark.parametrize("action,value", [("accept", True), ("accept", False), ("cancel", None), ("decline", None)])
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


@pytest.mark.parametrize("data", [{}, {"approve": 1}, {"approve": "true"}, {"approve": None}])
def test_approval_requires_boolean(data):
    with pytest.raises(ValidationError):
        Approval.model_validate(data)


@pytest.mark.parametrize("action,value,expected", [
    ("accept", True, "approved"),
    ("accept", False, "confirmation_declined"),
    ("cancel", None, "confirmation_cancelled"),
    ("decline", None, "confirmation_declined"),
])
def test_legacy_desktop_setting_uses_only_client_form(monkeypatch, action, value, expected):
    from unittest.mock import AsyncMock

    monkeypatch.setenv("CLIPFLOW_GRAPHICS_CONFIRMATION", "desktop")
    data = Approval(approve=value) if value is not None else None
    elicit = AsyncMock(return_value=SimpleNamespace(action=action, data=data))
    result = asyncio.run(approval.confirm_graphics(SimpleNamespace(elicit=elicit), "Test"))
    assert result == expected
    elicit.assert_awaited_once_with(message="Test", schema=Approval)


def test_missing_client_cannot_approve(monkeypatch):
    monkeypatch.setenv("CLIPFLOW_GRAPHICS_CONFIRMATION", "desktop")
    assert asyncio.run(approval.confirm_graphics(None, "Test")) == "confirmation_unavailable"
