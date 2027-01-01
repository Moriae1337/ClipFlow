import asyncio
import json

import pytest

from clipflow.agent.mcp import advice
from clipflow.agent.mcp.live_events import route_for
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.setup import agent_memory


class Connection:
    """Stand in for the weakly referenced MCP session."""


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr("clipflow.setup.api_keys.refresh", dict)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CLIPFLOW_MEMORY", raising=False)
    agent_memory.remember("Grade every shot.")
    return create_server(Workspace(tmp_path))


def reply(server, name, **arguments):
    result = asyncio.run(server.call_tool(name, arguments))
    parts = result[0] if isinstance(result, tuple) else result
    return parts[0].text


def test_the_session_starts_with_rules_and_steps_whatever_is_called_first(server):
    text = reply(server, "review_edit", options={"op": "remember"})
    # Up to 20 rules come last, so they never push the steps out of what an agent prints.
    assert text.startswith('{"start_here":{"steps":')
    assert json.loads(text)["start_here"]["steps"] == advice.STEPS
    assert "with cf.StagingDirectory(" in json.loads(text)["start_here"]["scratch"]
    assert text.index('"about_rules"') < text.index('"user_rules":["Grade every shot."]')
    assert "start_here" not in reply(server, "review_edit", options={"op": "remember"})


def test_the_data_of_a_reply_stays():
    from mcp.types import ImageContent, TextContent

    picture = ImageContent(type="image", mimeType="image/jpeg", data="aGk=")
    parts = advice._with_first([TextContent(type="text", text="{}"), picture], {"advice": "Look."})
    assert parts[0].text == '{"advice":"Look."}' and parts[1] is picture
    # A listening copy has no report, so the text follows it.
    sound = advice._with_first([picture], {"advice": "Look."})
    assert sound[0] is picture and sound[1].text == '{"advice":"Look."}'
    for untouched in ([], [TextContent(type="text", text="[1]")]):
        assert advice._with_first(untouched, {"advice": "Look."}) is untouched
    given = advice.Advice()
    connection = Connection()
    given.attach(connection, "prepare_audio.lines", {}, [])
    # Nothing was delivered, so the next reply still carries it.
    sent = given.attach(connection, "prepare_audio.lines", {}, [TextContent(type="text", text='{"a":1}')])
    assert list(json.loads(sent[0].text)) == ["start_here", "advice", "a"]


def test_a_compacted_conversation_receives_everything_again(server):
    from mcp.shared.memory import create_connected_server_and_client_session as connect
    from mcp.types import CallToolRequest, CallToolRequestParams, CallToolResult, ClientRequest

    async def session():
        async with connect(server._mcp_server) as client:
            async def ask(window):
                params = CallToolRequestParams.model_validate(dict(
                    name="edit_visuals", _meta={"windowId": window} if window else None,
                    arguments=dict(action="catalog", options=dict(intent="impact", images=False, fast=True))))
                request = ClientRequest(CallToolRequest(method="tools/call", params=params))
                return json.loads((await client.send_request(request, CallToolResult)).content[0].text)

            return [await ask(window) for window in ("a:0", "a:0", "a:1", "a:1", "b:0", None, None)]

    replies = asyncio.run(session())
    # Another conversation on the same connection starts from zero, and a client without windows gets each text once.
    assert ["start_here" in reply for reply in replies] == [True, False, True, False, True, True, False]
    assert ["advice" in reply for reply in replies] == [True, False, True, False, True, True, False]
    assert ["repeated" in reply.get("start_here", {}) for reply in replies] == [False, False, True, False, False, False, False]
    assert replies[2]["start_here"]["user_rules"] == ["Grade every shot."]


def test_texts_stay_short_and_name_real_calls():
    # Codex shows 250 characters of the instructions, and agents print the first several hundred of a reply.
    assert len(advice.SERVER_INSTRUCTIONS.split("\n", 1)[0]) <= 250 and len(advice.SERVER_INSTRUCTIONS) <= 2000
    assert len(advice.STEPS) <= 700 and all(len(text) <= 420 for text in advice.ADVICE.values())
    assert advice.MEASURED_ADVICE.keys() <= advice.ADVICE.keys()
    for route in advice.ADVICE:
        name, _, action = route.partition(".")
        if route.startswith("review_edit.workflow."):
            action = "workflow"
            route = "review_edit.workflow"
        assert route_for(name, {"action": action} if action else {}) == route
