"""Check anchored dialogue through the MCP SDK and the application."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.application.editing.dialogue_sync import DialogueBinding, align_dialogue
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.plan import EditPlan
from tests.integration.rendering import test_mapped_renderer as fixture

pytestmark = pytest.mark.core

media = fixture.media


def setup_plan(media):
    video, music, voice = media
    shot = fixture.clip(video, 1, 1, "ordinary")
    return Workspace(Path(video).parent), EditPlan(
        music_path=music, music_end=2, clips=[shot], dialogue_overlays=[fixture.line(voice, 1.22)]
    )


def test_mcp_dialogue_sync(media):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    workspace, plan = setup_plan(media)
    binding = dict(clip=0, overlay=0, stem_origin=1.2, words=[[0, 0.5]])
    request = dict(plan=plan.model_dump(mode="json"), bindings=[binding], fps=20)

    async def run():
        server = create_server(SimpleNamespace(workspace=workspace))
        for apply in [False, True]:
            result = await server.call_tool("align_dialogue", dict(**request, apply=apply))
            reply = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
            assert reply["applied"] == apply
            assert reply["bindings"][0]["voice_shift_ms"] == -20
            adjusted = EditPlan.model_validate(reply["plan"])
            assert adjusted.dialogue_overlays[0].timeline_start == pytest.approx(1.2 if apply else 1.22)

    anyio.run(run)


@pytest.mark.parametrize(
    "option,problem",
    [
        (dict(words=[[0.4, 0.6]]), "cut_word"),
        (dict(earliest=1.1), "outside_source_handles"),
        (dict(stem_origin=1.7), "outside_music_window"),
        (dict(stem_origin=0), "no_visible_overlap"),
    ],
)
def test_refuse_unsafe_alignment(media, option, problem):
    workspace, plan = setup_plan(media)
    binding = DialogueBinding(**dict(dict(clip=0, overlay=0, stem_origin=1.2), **option))
    response = align_dialogue(workspace, plan, [binding], 20, True)
    assert not response["applied"]
    assert problem in response["bindings"][0]["issues"]
    assert response["plan"] == plan.model_dump(mode="json")


def test_retimed_overlap(media):
    workspace, plan = setup_plan(media)
    plan.clips[0] = fixture.clip(media[0], 1, 0.5, "ordinary")
    plan.clips.append(fixture.clip(media[0], 1.5, 0.5, "fast"))
    binding = DialogueBinding(clip=0, overlay=0, stem_origin=1.2)
    response = align_dialogue(workspace, plan, [binding], 20, True)
    assert response["bindings"][0]["issues"] == ["retimed_overlap"]
