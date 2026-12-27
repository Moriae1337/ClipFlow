"""Guidance reaches the agent inside tool replies: the start once, each step's advice once, ahead of the data."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from clipflow.agent.mcp import advice
from clipflow.agent.mcp.live_events import route_for
from clipflow.agent.mcp.routes import ACTIONS
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.setup import taste


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr("clipflow.setup.api_keys.refresh", dict)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CLIPFLOW_MEMORY", raising=False)
    taste.remember("Grade every shot.")
    return create_server(SimpleNamespace(workspace=Workspace(tmp_path)))


def reply(server, name, **arguments):
    result = asyncio.run(server.call_tool(name, arguments))
    parts = result[0] if isinstance(result, tuple) else result
    return parts[0].text


def hint(route):
    return next(text for routes, text in advice.ADVICE if route in routes)


def test_the_session_starts_with_rules_and_steps_whatever_is_called_first(server):
    text = reply(server, "project_context", guide_for="mix_audio")
    # Up to 20 rules come last, so they never push the steps out of what an agent prints.
    assert text.startswith('{"start_here":{"steps":')
    assert json.loads(text)["start_here"]["steps"] == advice.STEPS
    assert text.index('"about_rules"') < text.index('"user_rules":["Grade every shot."]')
    assert "render" in json.loads(text)["actions"]
    assert "start_here" not in reply(server, "project_context", guide_for="mix_audio")
    # A compacted context loses the start, so the plain call always returns it.
    assert reply(server, "project_context").startswith('{"start_here"')


def test_advice_opens_the_first_reply_of_a_step_only(server):
    remember = dict(action="workflow", options=dict(op="remember"))
    reply(server, "review_edit", **remember)
    first = reply(server, "compose_layers", action="catalog", options=dict(intent="impact", images=False, fast=True))
    assert first.startswith('{"advice":')
    assert json.loads(first)["advice"] == hint("compose_layers.catalog")
    assert "advice" not in json.loads(reply(server, "compose_layers", action="catalog", options=dict(intent="impact", images=False, fast=True)))
    assert "advice" not in json.loads(reply(server, "review_edit", **remember))


def test_the_data_of_a_reply_stays():
    from mcp.types import ImageContent, TextContent

    picture = ImageContent(type="image", mimeType="image/jpeg", data="aGk=")
    parts = advice._with_first([TextContent(type="text", text="{}"), picture], {"advice": "Look."})
    assert parts[0].text == '{"advice":"Look."}' and parts[1] is picture
    # A listening copy has no report, so the text follows it.
    sound = advice._with_first([picture], {"advice": "Look."})
    assert sound[0] is picture and sound[1].text == '{"advice":"Look."}'
    for untouched in ([], [TextContent(type="text", text="[1]")], {"a": 1}):
        assert advice._with_first(untouched, {"advice": "Look."}) is untouched
    given = advice.Advice()
    connection = type("Connection", (), {})()
    given.attach(connection, "plan_cut", {}, {"a": 1})
    # Nothing was delivered, so the next reply still carries it.
    sent = given.attach(connection, "plan_cut", {}, [TextContent(type="text", text='{"a":1}')])
    assert list(json.loads(sent[0].text)) == ["start_here", "advice", "a"]


def test_a_compacted_conversation_receives_everything_again(server):
    from mcp.shared.memory import create_connected_server_and_client_session as connect
    from mcp.types import CallToolRequest, CallToolRequestParams, CallToolResult, ClientRequest

    async def session():
        async with connect(server._mcp_server) as client:
            async def ask(window):
                params = CallToolRequestParams.model_validate(dict(
                    name="compose_layers", _meta={"windowId": window} if window else None,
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
    assert len(advice.STEPS) <= 700 and all(len(text) <= 420 for _, text in advice.ADVICE)
    routes = [route for names, _ in advice.ADVICE for route in names]
    assert len(set(routes)) == len(routes)
    for route in routes:
        name, _, action = route.partition(".")
        assert name in ACTIONS or name in {"plan_cut", "check_cut", "preview_edit"}
        if not route.startswith("review_edit.workflow."):
            assert route_for(name, {"action": action} if action else {}) == route


def test_comment_advice_waits_for_a_comment():
    from mcp.types import TextContent

    def sent(op, **report):
        text = [TextContent(type="text", text=json.dumps(report))]
        return json.loads(given.attach(connection, "review_edit.workflow", {"options": {"op": op}}, text)[0].text)

    given, connection = advice.Advice(), type("Connection", (), {})()
    assert "advice" not in sent("feedback", feedback={"items": []})
    assert sent("status", feedback={"items": [{"id": 1}]})["advice"] == hint("review_edit.workflow.feedback")
    assert "advice" not in sent("feedback", feedback={"items": [{"id": 1}]})
    assert sent("start", stage="refine")["advice"] == hint("review_edit.workflow.start")


def test_sound_work_does_not_trigger_picture_instructions():
    from mcp.types import TextContent

    given, connection = advice.Advice(), type("Connection", (), {})()
    parts = [TextContent(type="text", text="{}")]
    result = given.attach(connection, "design_sound.search", {}, parts)
    hint = json.loads(result[0].text)["advice"]
    assert "design_sound.compare" in hint
    assert "compose_layers" not in hint and "explore_motion" not in hint


def test_export_guidance_is_independent_of_tempo_and_sound_repetition():
    from mcp.types import TextContent

    def guidance(speed, repeats):
        track = dict(role="sfx", events=[dict(path="clock.wav")] * repeats)
        plan = dict(edit=dict(clips=[dict(speed=speed)]), audio=dict(tracks=[track]))
        parts = [TextContent(type="text", text="{}")]
        connection = type("Connection", (), {})()
        result = advice.Advice().attach(connection, "export_edit.project", dict(options=dict(plan=plan)), parts)
        return json.loads(result[0].text)["advice"]

    assert guidance(1, 1) == guidance(0.5, 1) == guidance(1, 6)
