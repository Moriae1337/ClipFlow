"""Exercise real WAV publication and reuse through a fresh stdio server."""

import json
import os
import shutil
import sys
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf


def test_synthesis_operation_annotations(tmp_path):
    pytest.importorskip("mcp")
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.operations import create_operations

    registry = create_operations(SimpleNamespace(workspace=Workspace(tmp_path)), {"synthesize_sfx"})
    try:
        hints = registry.get("synthesize_sfx").annotations
        assert not hints.readOnlyHint and not hints.openWorldHint and not hints.destructiveHint
    finally:
        registry.close()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg for mix_audio")
def test_fresh_synthesis_and_mix(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "clipflow.interfaces.mcp_server", "--workspace", str(tmp_path)],
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
        )
        with anyio.fail_after(45), (tmp_path / "server.log").open("w") as log:
            async with stdio_client(params, errlog=log) as streams, ClientSession(*streams) as client:
                await client.initialize()
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                assert {"design_sound", "mix_audio"} <= tools.keys()

                async def call(name, action, **options):
                    result = await client.call_tool(name, dict(action=action, options=options))
                    assert not result.isError, result.content
                    return json.loads(result.content[0].text)

                bad = await client.call_tool("design_sound", dict(
                    action="synthesize", options=dict(recipe=dict(kind="wind", duration=11)),
                ))
                assert bad.isError and not list(tmp_path.rglob("*.wav"))
                events = []
                for kind in ("whoosh", "impact", "glitch", "wind", "crackle", "ui_click"):
                    effect = await call("design_sound", "synthesize", recipe=dict(kind=kind, duration=0.100001, seed=19))
                    path = tmp_path / effect["path"]
                    assert path.is_relative_to(tmp_path / "output" / "mcp")
                    pcm, rate = sf.read(path, dtype="int16")
                    assert rate == effect["sample_rate"] == 48000
                    assert pcm.shape == (4800,) and effect["duration"] == 0.1
                    assert pcm[0] == pcm[-1] == 0 and np.any(pcm)
                    assert effect["sample_peak_dbfs"] == pytest.approx(-12, abs=0.002)
                    recipe = json.loads((tmp_path / effect["recipe_path"]).read_text())
                    assert recipe == effect["recipe"]
                    replay = await call("design_sound", "synthesize", recipe=recipe)
                    assert replay["path"] != effect["path"]
                    assert replay["sha256"] == effect["sha256"] == sha256(path.read_bytes()).hexdigest()
                    events.append(dict(effect["event"], at=len(events) * 0.2))
                events.append(dict(events[0], at=1.2))
                track = dict(name="Effects", role="sfx", events=events)
                mix = await call("mix_audio", "render", plan=dict(duration=1.4, tracks=[track]))
                assert mix["premaster_over_fs"] == 0 and mix["peak_dbtp"] < 0
                assert len(mix["events"]) == 7
                assert not any(e["trimmed"] or e["source_short"] for e in mix["events"])
                master, rate = sf.read(tmp_path / mix["master"])
                assert rate == 48000 and master.shape == (67200, 2)
                assert np.max(np.abs(master)) < 1
                for region in master.reshape(7, 9600, 2):
                    assert np.any(region[:4800]) and not np.any(region[4800:])
                np.testing.assert_array_equal(master[:4800], master[57600:62400])

    anyio.run(run)
