"""Verify scoped edits and exact replay from new and original mix snapshots."""

import json
import shutil
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow.application.editing.audio_revision import inspect_audio_plan, revise_audio_effect
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.rendering.audio_timeline import mix_timeline


@pytest.fixture
def source(tmp_path):
    data = dict(duration=2, tracks=[
        dict(name="Contact", role="sfx", events=[dict(path="click.wav", at=.8, duration=.1)],
             effects=[dict(id="d", kind="delay", delay_ms=180, repeats=1, mix=1),
                      dict(id="filter", kind="lowpass", cutoff_hz=5000)]),
        dict(name="Other", role="scene", events=[dict(path="click.wav", at=.2, duration=.1)],
             effects=[dict(id="d", kind="highpass", cutoff_hz=90)]),
    ])
    path = tmp_path / "audio.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    ws = Workspace(tmp_path)
    info = inspect_audio_plan(ws, path.name)
    return ws, dict(path=path.name, expected_version=info["version"], track="Contact", effect_id="d")


def test_single_field_and_reopened_pcm(source):
    ws, args = source
    path = ws.root / args["path"]
    raw = path.read_bytes()
    expected = json.loads(raw)
    expected["tracks"][0]["effects"][0]["mix"] = .35
    result = revise_audio_effect(ws, **args, changes={"mix": .35})
    child = ws.root / result["path"]
    assert child != path and path.read_bytes() == raw
    assert json.loads(child.read_bytes()) == result["plan"] == expected
    assert inspect_audio_plan(ws, result["path"])["version"] == result["version"]
    assert list(child.parent.iterdir()) == [child]
    x = np.zeros((4800, 2), np.float32)
    x[10] = .5

    def replay(data):
        return mix_timeline(AudioTimeline.model_validate(data), lambda *_: x)[0]

    dry = replay(json.loads(raw))
    wet = replay(json.loads(child.read_bytes()))
    np.testing.assert_array_equal(wet, replay(result["plan"]))
    assert not np.array_equal(dry, wet)
    np.testing.assert_array_equal(dry[:24000], wet[:24000])
    restored = revise_audio_effect(ws, result["path"], result["version"], "Contact", "d", {"mix": 1})
    np.testing.assert_array_equal(dry, replay(restored["plan"]))


@pytest.mark.parametrize("overrides,reason", [
    (dict(expected_version="stale"), "version conflict"), (dict(track="unknown"), "Unknown audio track"),
    (dict(effect_id="gone"), "Unknown effect"), (dict(position=2), "Position"),
    (dict(position=-1), "Position"), (dict(changes={"kind": "reverb"}), "identity"),
    (dict(changes={"id": "new"}), "identity"), (dict(changes={"mix": 1.1}), "validation"),
    (dict(changes={"bpm": 120}), "delay_ms"), (dict(changes={}), "Supply"),
])
def test_bad_revision_publishes_nothing(source, overrides, reason):
    ws, args = source
    raw = (ws.root / args["path"]).read_bytes()
    with pytest.raises(ValueError, match=reason):
        revise_audio_effect(ws, **{**args, "changes": {"enabled": False}, **overrides})
    assert not (ws.root / "output").exists()
    assert (ws.root / args["path"]).read_bytes() == raw


def test_changed_parent_and_workspace_boundary(source):
    ws, args = source
    path = ws.root / args["path"]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="version conflict"):
        revise_audio_effect(ws, **args, changes={"mix": .4})
    for name in ("../audio.json", "unrelated.json"):
        with pytest.raises(ValueError):
            inspect_audio_plan(ws, name)
    assert not (ws.root / "output").exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_mcp_inspect_reorder_disable_and_render(source):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    ws, args = source
    x = np.zeros(4800, np.float32)
    x[0] = .5
    sf.write(ws.root / "click.wav", x, 48000)

    async def run():
        server = create_server(SimpleNamespace(workspace=ws))
        tools = {t.name: t for t in await server.list_tools()}
        assert tools["inspect_audio_plan"].annotations.readOnlyHint
        assert not tools["revise_audio_effect"].annotations.readOnlyHint

        async def call(name, **params):
            result = await server.call_tool(name, params)
            return result[1] if isinstance(result, tuple) else json.loads(result[0].text)

        info = await call("inspect_audio_plan", path=args["path"])
        assert info["version"] == args["expected_version"]
        assert info["tracks"][0]["effects"][0]["id"] == "d"
        parent = json.loads((ws.root / args["path"]).read_bytes())
        expected = deepcopy(parent)
        expected["tracks"][0]["effects"].reverse()
        moved = await call("revise_audio_effect", **args, position=1)
        assert moved["order"] == ["filter", "d"] and moved["plan"] == expected
        disabled = await call("revise_audio_effect", path=moved["path"], expected_version=moved["version"],
                              track="Contact", effect_id="d", changes={"enabled": False})
        expected["tracks"][0]["effects"][1]["enabled"] = False
        assert disabled["plan"] == expected
        timing = dict(track="Contact", start_s=.5, end_s=1.2)
        original = await call("mix_audio", plan=parent, timing=timing)
        revised = await call("mix_audio", plan=disabled["plan"], timing=timing)
        # Both chains retain the low-pass filter, whose impulse peak can follow its onset.
        assert original["timing"]["delta_samples"] - revised["timing"]["delta_samples"] == 8640
        assert original["timing"]["before"] == revised["timing"]["before"]
        assert (await call("inspect_audio_plan", path=revised["plan"]))["tracks"][0]["name"] == "Contact"

    anyio.run(run)
