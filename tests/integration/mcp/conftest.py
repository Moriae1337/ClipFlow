"""Keep replies free of session guidance where a test compares them exactly."""

import pytest

from clipflow.agent.mcp.advice import Advice
from tests.helpers.compact import client


@pytest.fixture
def editor(tmp_path):
    """Create a compact MCP server in this test's workspace."""
    return client(tmp_path)


@pytest.fixture
def server(tmp_path):
    from clipflow.agent.mcp.server import create_server
    from clipflow.core.workspace import Workspace

    return create_server(Workspace(tmp_path))


@pytest.fixture(autouse=True)
def plain_replies(request, monkeypatch):
    """Leave out the guidance everywhere but in the modules that test it."""
    if request.module.__name__.rpartition(".")[2] not in ("test_advice", "test_claude_client"):
        monkeypatch.setattr(Advice, "attach", lambda self, connection, route, arguments, result, *_: result)
