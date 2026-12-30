"""Exercise the Codex lifecycle contract without trusting hooks or calling a model."""

import pytest

from tests.helpers.compact import client, event, render, respond, review

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def test_render_does_not_schedule_another_pass(tmp_path, monkeypatch):
    server = client(tmp_path)
    assert event(server, "UserPromptSubmit") == {}
    respond(monkeypatch, output="cut.mp4")
    assert "review_workflow" not in render(server)
    assert event(server) == {}


@pytest.mark.parametrize("op", ["start", "advance", "status", "resume"])
def test_removed_operations_are_rejected(tmp_path, op):
    with pytest.raises(ToolError, match="Choose publish"):
        review(client(tmp_path), op=op)
