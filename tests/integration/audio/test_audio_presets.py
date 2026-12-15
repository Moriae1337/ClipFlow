"""Check preset portability, validation and exact playback through fresh MCP processes."""

import json
import os
import shutil
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import soundfile as sf

from clipflow.application.editing.audio_effect_catalog import audio_effect_catalog
from clipflow.application.editing.audio_presets import (
    apply_audio_preset,
    inspect_audio_preset,
    list_audio_presets,
    save_audio_preset,
)
from clipflow.application.mcp.workspace import Workspace

CHAIN = [
    dict(id="filter", kind="lowpass", cutoff_hz=dict(keys=[
        dict(at=0, value=750, outgoing=dict(value=1500)), dict(at=1, value=6000),
    ])),
    dict(id="echo", kind="delay", delay_ms=100, repeats=1, mix=.35),
    dict(id="off", kind="compressor", enabled=False),
]


def _plan(name, effects, media="click.wav"):
    return dict(duration=1, tracks=[
        dict(name=name, role="sfx", events=[dict(path=media, at=.2, duration=.1)], effects=effects),
        dict(name="Other", role="scene", gain_db=-12, events=[dict(path=media, at=.6, duration=.1)],
             effects=[dict(id="echo", kind="highpass", cutoff_hz=90)]),
    ])


@pytest.fixture
def library(tmp_path):
    ws = Workspace(tmp_path)
    raw = json.dumps(_plan("Target", [dict(id="echo", kind="highpass", cutoff_hz=200)])).encode()
    (tmp_path / "audio.json").write_bytes(raw)
    target = dict(path="audio.json", expected_version=sha256(raw).hexdigest(), track="Target")
    return ws, target, dict(format="clipflow.audio-preset/1", name="Echo", effects=deepcopy(CHAIN))


def _reference(saved):
    return {key: saved[key] for key in ("preset_id", "preset_version")}


def test_existing_chain_and_version_conflicts(library):
    ws, target, recipe = library
    saved = save_audio_preset(ws, recipe=recipe)
    args = dict(**target, **_reference(saved))
    original = (ws.root / "audio.json").read_bytes()
    with pytest.raises(ValueError, match="ID conflict"):
        apply_audio_preset(ws, **args)
    with pytest.raises(ValueError, match="plan version conflict"):
        apply_audio_preset(ws, **dict(args, expected_version="old"))
    with pytest.raises(ValueError, match="plan version conflict"):
        save_audio_preset(ws, name="Old", **dict(target, expected_version="old"))
    path = next(ws.root.rglob(saved["preset_id"] + ".json"))
    raw = path.read_bytes()
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="preset version conflict"):
        apply_audio_preset(ws, **args)
    assert not (ws.root / "output").exists()
    path.write_bytes(raw)
    result = apply_audio_preset(ws, **args, prefix="hit_")
    assert result["order"] == ["echo", "hit_filter", "hit_echo", "hit_off"]
    expected = json.loads(original)
    new = json.loads((ws.root / result["path"]).read_bytes())
    assert new == result["plan"]
    del new["tracks"][0]["effects"][1:]
    assert new == expected and (ws.root / "audio.json").read_bytes() == original


@pytest.mark.parametrize("effects", [
    [], [CHAIN[0], CHAIN[0]],
    [dict(kind="compressor", id="c", sidechain_track="Other", enabled=False)],
    [dict(kind="compressor", id="c", sidechain_track="Other", mix=0)],
    [dict(kind="compressor", id="c", sidechain_track="Other")],
])
def test_reject_dependent_or_invalid_chains(library, effects):
    ws, target, recipe = library
    with pytest.raises(ValueError):
        save_audio_preset(ws, recipe=dict(recipe, effects=effects))
    raw = json.dumps(_plan("Target", effects)).encode()
    (ws.root / "audio.json").write_bytes(raw)
    with pytest.raises(ValueError):
        save_audio_preset(ws, name="Invalid", **dict(target, expected_version=sha256(raw).hexdigest()))
    assert list_audio_presets(ws)["presets"] == []
    assert not (ws.root / ".clipflow-library").exists()


def test_short_timeline(library):
    ws, target, recipe = library
    recipe["effects"] = [dict(id="stop", kind="tape_stop", start_s=.8, duration_s=.2, resume_s=1.5)]
    saved = save_audio_preset(ws, recipe=recipe)
    with pytest.raises(ValueError, match="beyond the timeline"):
        apply_audio_preset(ws, **target, **_reference(saved))
    assert not (ws.root / "output").exists()


def test_library_boundaries_and_bad_files(library):
    ws, target, recipe = library
    for invalid in (dict(recipe, format="unknown"), dict(recipe, path="source.wav"), dict(recipe, name=" ")):
        with pytest.raises(ValueError):
            save_audio_preset(ws, recipe=invalid)
    with pytest.raises(ValueError):
        save_audio_preset(ws, **target, recipe=recipe)
    with pytest.raises(ValueError):
        inspect_audio_preset(ws, "../audio.json")
    recipe["name"] = "../Echo"
    a = save_audio_preset(ws, recipe=recipe)
    recipe["effects"].reverse()
    b = save_audio_preset(ws, recipe=recipe)
    assert a["preset_id"] != b["preset_id"]
    folder = ws.root / ".clipflow-library" / "audio-presets"
    path = folder / (a["preset_id"] + ".json")
    path.write_bytes(b"{" + b" " * (8 * 1024 * 1024))
    with pytest.raises(ValueError, match="8 MiB"):
        inspect_audio_preset(ws, a["preset_id"])
    path.write_text("{}", encoding="utf-8")
    found = list_audio_presets(ws, "ECHO")
    assert found["invalid_ids"] == [a["preset_id"]]
    assert found["presets"] == [dict(_reference(b), name=b["name"], kinds=["compressor", "delay", "lowpass"])]
    path.unlink()
    os.link(ws.root / "audio.json", path)
    with pytest.raises(ValueError, match="regular"):
        inspect_audio_preset(ws, a["preset_id"])


def test_content_identity_and_no_overwrite(library):
    ws, _, recipe = library
    first = save_audio_preset(ws, recipe=recipe)
    path = next(ws.root.rglob(first["preset_id"] + ".json"))
    original = path.read_bytes()
    clone = inspect_audio_preset(ws, first["preset_id"])["recipe"]
    clone["name"] = "Different label"
    for effect in clone["effects"]:
        effect["id"] = "new_" + effect["id"]
    assert save_audio_preset(ws, recipe=clone) == dict(first, reused=True)
    assert path.read_bytes() == original
    assert len(list(path.parent.iterdir())) == 1
    for field, value in [("mix", .25), ("enabled", False)]:
        changed = deepcopy(clone)
        changed["effects"][1][field] = value
        assert not save_audio_preset(ws, recipe=changed)["reused"]
    clone["effects"][0]["cutoff_hz"]["keys"][0]["outgoing"]["value"] += 1
    assert not save_audio_preset(ws, recipe=clone)["reused"]
    assert len(list_audio_presets(ws)["presets"]) == 4
    path.write_text(json.dumps(clone), encoding="utf-8")
    with pytest.raises(ValueError, match="content"):
        save_audio_preset(ws, recipe=recipe)
    assert json.loads(path.read_bytes()) == clone


def test_catalog_round_trip(library):
    ws, _, recipe = library
    kinds = [entry["kind"] for entry in audio_effect_catalog()["effects"]]
    recipe["effects"] = [dict(audio_effect_catalog(kind=k)["example"], id=k) for k in kinds]
    saved = save_audio_preset(ws, recipe=recipe)
    reopened = inspect_audio_preset(ws, saved["preset_id"])
    assert saved["preset_version"] == reopened["preset_version"]
    assert [e["kind"] for e in reopened["recipe"]["effects"]] == kinds


@asynccontextmanager
async def _server(root):
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "clipflow.interfaces.mcp_server", "--workspace", str(root)],
                                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                                            PYTHONPATH=os.pathsep.join(sys.path)))
    async with AsyncExitStack() as stack:
        stack.enter_context(anyio.fail_after(30))
        log = stack.enter_context((root / "server.log").open("w", encoding="utf-8"))
        streams = await stack.enter_async_context(stdio_client(params, errlog=log))
        session = await stack.enter_async_context(ClientSession(*streams))
        await session.initialize()
        tools = {t.name: t for t in (await session.list_tools()).tools}
        for verb in ("save", "list", "inspect", "apply"):
            name = verb + ("_audio_presets" if verb == "list" else "_audio_preset")
            assert tools[name].annotations.readOnlyHint == (verb in ("list", "inspect"))

        async def call(operation, **kwargs):
            result = await session.call_tool(operation, kwargs)
            assert not result.isError, result.content
            return json.loads(result.content[0].text)

        yield call


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_fresh_mcp_replay_and_transfer(tmp_path):
    pytest.importorskip("mcp")
    import anyio

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    x = np.random.default_rng(404).uniform(-.03, .03, 4800)
    x[20] = .5
    sf.write(first / "click.wav", x, 48000)
    sf.write(first / "copy.wav", x, 48000)
    sf.write(second / "copy.wav", x, 48000)

    async def run():
        async with _server(first) as call:
            source = await call("mix_audio", plan=_plan("Contact", CHAIN))
            info = await call("inspect_audio_plan", path=source["plan"])
            saved = await call("save_audio_preset", name="Short echo", path=info["path"],
                               expected_version=info["version"], track="Contact")
        original = (first / source["plan"]).read_bytes()
        (first / "click.wav").unlink()
        async with _server(first) as call:
            found = await call("list_audio_presets", query="ECHO")
            assert found["presets"] == [
                dict(_reference(saved), name="Short echo", kinds=["lowpass", "delay", "compressor"])
            ]
            again = await call("save_audio_preset", name="Renamed", path=info["path"],
                               expected_version=info["version"], track="Contact")
            assert again == dict(saved, reused=True)
            reopened = await call("inspect_audio_preset", preset_id=found["presets"][0]["preset_id"])
            recipe = reopened["recipe"]
            assert set(recipe) == {"format", "name", "effects"}
            assert recipe["effects"] == info["tracks"][0]["effects"]
            assert "click.wav" not in json.dumps(recipe)
            assert _reference(reopened) == _reference(saved)
        for root in (first, second):
            async with _server(root) as call:
                ref = _reference(saved)
                if root == second:
                    assert not (await call("list_audio_presets"))["presets"]
                    imported = await call("save_audio_preset", recipe=recipe)
                    assert not imported["reused"]
                    ref = _reference(imported)
                    assert ref["preset_id"] == saved["preset_id"]
                dry = await call("mix_audio", plan=_plan("Impact", [], "copy.wav"))
                parent = (root / dry["plan"]).read_bytes()
                dest = await call("inspect_audio_plan", path=dry["plan"])
                applied = await call("apply_audio_preset", path=dest["path"], expected_version=dest["version"],
                                     track="Impact", **ref)
                expected = json.loads(parent)
                expected["tracks"][0]["effects"] = deepcopy(recipe["effects"])
                assert expected == applied["plan"] == json.loads((root / applied["path"]).read_bytes())
                assert (root / dry["plan"]).read_bytes() == parent
                assert (first / source["plan"]).read_bytes() == original
                wet = await call("mix_audio", plan=applied["plan"])
                control = sf.read(first / source["master"])[0]
                np.testing.assert_array_equal(control, sf.read(root / wet["master"])[0])
                assert not np.array_equal(control, sf.read(root / dry["master"])[0])
                child = await call("inspect_audio_plan", path=applied["path"])
                edit = await call("revise_audio_effect", path=child["path"], expected_version=child["version"],
                                  track="Impact", effect_id="echo", changes={"mix": .1})
                expected["tracks"][0]["effects"][1]["mix"] = .1
                assert edit["plan"] == expected

    anyio.run(run)
