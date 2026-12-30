"""Exercise compact MCP requests and the review lifecycle in isolated workspaces."""

import asyncio
import json

from clipflow.agent.mcp.routes import RoutedActions
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from tests.helpers.paths import PROJECT_ROOT


def client(path):
    return create_server(Workspace(path))


def report(server, name, **arguments):
    """Read the first JSON block of a compact reply."""
    reply = asyncio.run(server.call_tool(name, arguments))
    return json.loads(reply[0].text)


def visuals(server, action, **options):
    return report(server, "edit_visuals", action=action, options=options)


def review(server, action="workflow", **options):
    return report(server, "review_edit", action=action, options=options)


def render(server, **args):
    return report(server, "edit_visuals", action="enhance", options={}, **args)


def event(server, name="Stop", active=False):
    config = json.loads((PROJECT_ROOT / ".codex/hooks.json").read_text(encoding="utf8"))["hooks"]
    handler = config[name][0]["hooks"][0]
    assert (handler["server"], handler["tool"], handler["type"]) == ("clipflow", "review_edit", "mcp_tool")
    assert handler["timeout"] <= 3
    values = {"session_id": "session", "turn_id": "turn", "stop_hook_active": active}
    args = handler["input"]
    for k, v in args["options"].items():
        if v.startswith("${"):
            args["options"][k] = values[v[2:-1]]
    return review(server, args["action"], **args["options"])


def respond(monkeypatch, **report):
    async def fake(self, group, action, options):
        return report

    monkeypatch.setattr(RoutedActions, "call", fake)
