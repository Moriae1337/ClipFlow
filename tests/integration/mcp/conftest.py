"""Keep replies free of session guidance where a test compares them exactly."""

import pytest

from clipflow.agent.mcp.advice import Advice


@pytest.fixture(autouse=True)
def plain_replies(request, monkeypatch):
    """Leave out the guidance everywhere but in the module that tests it."""
    if request.module.__name__.rpartition(".")[2] != "test_advice":
        monkeypatch.setattr(Advice, "attach", lambda self, connection, route, arguments, result, window=None: result)
