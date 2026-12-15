"""Check scene handoff, audio revisions and project replay on local test signals."""

import json

import pytest

from clipflow.application.editing.audio_handoff import cut_audio_plan
from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace


@pytest.fixture
def cut(tmp_path):
    for path in ("background.wav", "voice.wav", "scene.wav"):
        (tmp_path / path).touch()
    edit = dict(music_path="background.wav", music_start=40, music_end=46,
                clips=[dict(asset_path="base.mp4", source_start=0, source_end=6,
                            timeline_start=40, timeline_end=46)],
                dialogue_overlays=[dict(asset_path="voice.wav", source_start=.2, source_end=1.2,
                                        timeline_start=40.5, gain=.5, music_duck=.5)])
    (tmp_path / "edit.json").write_text(json.dumps(edit))
    return Workspace(tmp_path), dict(plan="edit.json", preview="preview.mp4", source_effects=True,
                                     scene_audio=dict(status="included", path="scene.wav"))


async def call(server, name, **params):
    result = await server.call_tool(name, params)
    return result[1] if isinstance(result, tuple) else json.loads(result[0].text)


def test_cut_audio_plan_mcp(cut, monkeypatch):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    ws, result = cut
    jobs = EditJobs(ws, operations=object())
    monkeypatch.setattr(jobs, "_finished_cut", lambda found: result)
    monkeypatch.setattr(jobs, "_cut_file", lambda key, name: ws.root / name)

    async def run():
        server = create_server(jobs)
        assert next(t for t in await server.list_tools() if t.name == "cut_audio_plan").annotations.readOnlyHint
        return await call(server, "cut_audio_plan", plans=["chapter.edit_plan.json"])

    handoff = anyio.run(run)
    tracks = handoff["plan"]["tracks"]
    assert handoff["warnings"] and handoff["plan"]["duration"] == 6
    assert [t["role"] for t in tracks] == ["music", "voice", "scene"]
    assert tracks[0]["events"][0]["offset"] == 40
    voice = tracks[1]["events"][0]
    assert (voice["path"], voice["at"], voice["offset"], voice["duration"]) == ("voice.wav", .5, .2, 1)
    assert voice["gain_db"] == voice["duck_db"] == pytest.approx(-6.0206)
    assert tracks[2]["events"][0]["path"] == "scene.wav"
    assert handoff["edit"]["music_start"] == 40


@pytest.mark.parametrize("status", ["unverified", "failed", "empty", "disabled"])
def test_scene_status(cut, status):
    ws, result = cut
    result.update(scene_audio=dict(status=status), source_effects=False)
    if status in {"failed", "unverified"}:
        with pytest.raises(ValueError, match="unverified"):
            cut_audio_plan(ws, result)
    else:
        handoff = cut_audio_plan(ws, result)
        assert [t["role"] for t in handoff["plan"]["tracks"]] == ["music", "voice"]
        assert status in handoff["warnings"][-1]


def test_missing_scene_file(cut):
    ws, result = cut
    result["scene_audio"]["path"] = "missing.wav"
    with pytest.raises(FileNotFoundError):
        cut_audio_plan(ws, result)
