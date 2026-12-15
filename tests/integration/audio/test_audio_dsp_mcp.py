"""Exercise the production stdio entry point with nonmusical PCM fixtures."""

import json
import os
import sys
from hashlib import sha256

import numpy as np
import pytest
import soundfile as sf

from clipflow.application.editing.audio_dsp import apply_audio_dsp, inspect_audio_dsp, save_audio_dsp
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.audio_dsp import AudioDSP

RECIPE = {
    "format": "clipflow.audio-dsp/1",
    "nodes": [
        {"op": "abs", "source": 0},
        {"op": "mean", "source": 1, "frames": 32},
        {"op": "multiply", "source": 0, "other": 2},
    ],
}


def test_workspace_and_file_limits(tmp_path):
    ws = Workspace(tmp_path)
    recipe = AudioDSP.model_validate(RECIPE)
    saved = save_audio_dsp(ws, recipe)
    assert save_audio_dsp(ws, recipe) == saved
    path = tmp_path / saved["path"]
    path.write_bytes(bytes(8193))
    with pytest.raises(ValueError, match="8 KiB"):
        inspect_audio_dsp(ws, saved["recipe_id"])
    with pytest.raises(ValueError):
        inspect_audio_dsp(ws, "../outside")
    source = tmp_path / "sound.wav"
    for raw in (bytes(1048577), b"invalid"):
        source.write_bytes(raw)
        with pytest.raises(ValueError):
            apply_audio_dsp(ws, source.name, recipe, None, False)
    sf.write(source, np.zeros(400), 8000, subtype="PCM_24")
    with pytest.raises(ValueError, match="PCM16"):
        apply_audio_dsp(ws, source.name, recipe, None, False)
    with pytest.raises(ValueError, match="workspace"):
        apply_audio_dsp(ws, "../outside.wav", recipe, None, False)
    assert not (tmp_path / "output").exists()


def test_fresh_dsp_server(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    noise = np.random.default_rng(42).integers(-16000, 16000, size=8000, dtype=np.int16)
    click = np.zeros(8000, dtype=np.int16)
    click[100] = -16384
    for name, data in [("noise", noise), ("click", click), ("silence", np.zeros_like(click))]:
        sf.write(tmp_path / f"{name}.wav", data, 8000, subtype="PCM_16")

    async def check():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "clipflow.interfaces.mcp_server", "--workspace", str(tmp_path)],
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
        )
        with anyio.fail_after(45), (tmp_path / "server.log").open("w") as log:
            async with stdio_client(params, errlog=log) as streams, ClientSession(*streams) as client:
                await client.initialize()
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                assert tools["inspect_audio_dsp"].annotations.readOnlyHint
                assert tools["apply_audio_dsp"].meta["clipflow/examples"][0]["recipe"] == RECIPE

                async def call(name, **args):
                    result = await client.call_tool(name, args)
                    assert not result.isError, result.content
                    return json.loads(result.content[0].text)

                for args in [
                    {},
                    {"recipe": dict(RECIPE, format="unknown")},
                    {"recipe": RECIPE, "recipe_id": "ambiguous"},
                    {"recipe": dict(RECIPE, nodes=[dict(op="abs", source=1)])},
                ]:
                    assert (
                        await client.call_tool("apply_audio_dsp", dict(audio="noise.wav", **args))
                    ).isError
                trial = await call("apply_audio_dsp", audio="noise.wav", recipe=RECIPE, measure_only=True)
                assert "output" not in trial and len(list(tmp_path.rglob("*.wav"))) == 3
                saved = await call("save_audio_dsp", recipe=RECIPE)
                ref = dict(recipe_id=saved["recipe_id"])
                assert (await call("inspect_audio_dsp", **ref))["recipe"] == RECIPE
                for name in ["noise", "click", "silence"]:
                    report = await call("apply_audio_dsp", audio=f"{name}.wav", **ref)
                    path = tmp_path / report["output"]
                    assert report["output_sha256"] == sha256(path.read_bytes()).hexdigest()
                    assert report["recipe_sha256"] == ref["recipe_id"]
                    assert (
                        report["input_sha256"] == sha256((tmp_path / f"{name}.wav").read_bytes()).hexdigest()
                    )
                    samples, rate = sf.read(path, dtype="int16")
                    assert rate == len(samples) == 8000
                    if name == "noise":
                        assert report["output_sha256"] == trial["output_sha256"]
                        x = noise / 32768.0
                        envelope = np.convolve(abs(x), np.ones(32) / 32)[: len(x)]
                        np.testing.assert_array_equal(samples, np.rint(noise * envelope))
                    elif name == "click":
                        assert np.count_nonzero(samples) == 1 and samples[100] == -256
                    else:
                        assert not samples.any()
                (tmp_path / saved["path"]).write_text(json.dumps(dict(RECIPE, nodes=RECIPE["nodes"][:1])))
                bad = await client.call_tool("apply_audio_dsp", dict(audio="click.wav", **ref))
                assert bad.isError and "ID mismatch" in bad.content[0].text
                assert len(list(tmp_path.rglob("*.wav"))) == 6

    anyio.run(check)
