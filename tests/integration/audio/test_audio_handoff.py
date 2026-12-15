"""Check scene handoff, audio revisions and project replay on local test signals."""

import json
from copy import deepcopy

import numpy as np
import pytest

from clipflow.application.editing.audio_handoff import cut_audio_plan
from clipflow.application.editing.audio_revision import inspect_audio_plan, revise_audio_gain
from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.rendering.audio_timeline import mix_timeline

RATE = 48000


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


def test_gain_siblings_and_parent_version(tmp_path):
    ws = Workspace(tmp_path)
    path = tmp_path / "audio.json"
    events = [dict(path="hit.wav", at=i, duration=.1) for i in (1, 3)]
    plan = dict(duration=6, tracks=[dict(name="Hits", role="sfx", events=events,
                                       effects=[dict(id="lp", kind="lowpass", cutoff_hz=5000)],
                                       envelope=[dict(at=0, db=-1)])])
    path.write_text(json.dumps(plan))
    raw = path.read_bytes()
    info = inspect_audio_plan(ws, path.name)
    assert "plan" not in info
    args = dict(path=path.name, expected_version=info["version"], track="Hits", gain_db=-3)
    for override in [dict(event=-1), dict(event=2), dict(track="Other"), dict(gain_db=37),
                     dict(expected_version="stale")]:
        with pytest.raises(ValueError):
            revise_audio_gain(ws, **{**args, **override})
    assert not (tmp_path / "output").exists()
    first = revise_audio_gain(ws, **args, event=1)
    second = revise_audio_gain(ws, **args)
    assert first["path"] != second["path"] and first["version"] != second["version"]
    assert first["parent_version"] == second["parent_version"] == info["version"]
    expected = deepcopy(plan)
    expected["tracks"][0]["events"][1]["gain_db"] = -3
    assert first["plan"] == expected == inspect_audio_plan(ws, first["path"], True)["plan"]
    assert path.read_bytes() == raw
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="version conflict"):
        revise_audio_gain(ws, **args)


def db(signal, reference):
    return 10 * np.log10(np.sum(signal ** 2) / np.sum(reference ** 2))


def test_selective_duck_and_strongest_overlap():
    def read(path, offset, duration):
        samples = np.zeros((round(RATE * duration), 2), dtype=np.float32)
        if path != "silent":
            samples[:, int(path == "ambience")] = .1
        return samples

    def mix(*tracks):
        return mix_timeline(AudioTimeline(duration=6, tracks=list(tracks)), read)[0]

    music, room = [dict(name=r, role=r, events=[dict(path=r, at=0, duration=6)])
                   for r in ("music", "ambience")]
    voice = dict(name="Voice", role="voice", events=[
        dict(path="silent", at=2, duration=2, duck_db=-6),
        dict(path="silent", at=3, duration=2, duck_db=-9),
    ])
    base = mix(music, room)
    both = mix(music, room, voice)
    np.testing.assert_array_equal(base[:, 1], both[:, 1])
    np.testing.assert_array_equal(base, mix(music, room, dict(voice, muted=True)))
    for second, level in enumerate([0, 0, -6, -9, -9, 0]):
        window = slice(second * RATE + 4800, (second + 1) * RATE - 4800)
        assert db(both[window, 0], base[window, 0]) == pytest.approx(level, abs=.001)
    points = [(0, 0), (1.92, 0), (2, -4), (4, -4), (4.08, 0), (6, 0)]
    selected = mix(music, dict(room, gain_db=-6, envelope=[dict(at=t, db=g) for t, g in points]))
    np.testing.assert_array_equal(base[:, 0], selected[:, 0])
    assert db(selected[:RATE, 1], base[:RATE, 1]) == pytest.approx(-6, abs=.001)
    assert db(selected[2*RATE:4*RATE, 1], base[2*RATE:4*RATE, 1]) == pytest.approx(-10, abs=.001)
