"""Check published examples against live processor behavior."""

import json
import shutil
from types import SimpleNamespace
from typing import get_args

import numpy as np
import pytest

from clipflow.core.contracts.sound.audio_effects import AudioEffect
from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
from clipflow.sound.effect_catalog import audio_effect_catalog
from clipflow.sound.mix.mix_render import mix_timeline

KINDS = [k for model in get_args(AudioEffect) for k in get_args(model.model_fields["kind"].annotation)]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_example_processes_real_noise(subtests):
    x = np.random.default_rng(1504).normal(0, .09, (96000, 2)).astype("float32")
    x[:24000] *= .02
    x.flags.writeable = False
    assert KINDS
    for kind in KINDS:
        with subtests.test(kind=kind):
            detail = audio_effect_catalog(kind=kind)
            assert detail["scope"] == "track" and detail["example"]["kind"] == kind
            assert detail["units"]["mix"] == "fraction"
            assert detail["parameters"]["properties"]["mix"]
            plan = AudioTimeline(duration=2, tracks=[dict(name="a", role="sfx", effects=[detail["example"]],
                                                        events=[dict(path="x", at=0, duration=2)])])
            y, _ = mix_timeline(plan, lambda *_: x)
            assert y.shape == x.shape and np.isfinite(y).all() and not np.array_equal(x, y)


def test_mcp_catalog_and_example():
    pytest.importorskip("mcp")
    import anyio

    from tests.helpers.operations_server import create_server

    async def check():
        server = create_server(SimpleNamespace())
        tools = {tool.name: tool for tool in await server.list_tools()}
        assert tools["audio_effect_catalog"].annotations.readOnlyHint
        description = tools["mix_audio"].description
        example, _ = json.JSONDecoder().raw_decode(description[description.index('{"duration"'):])
        assert AudioTimeline.model_validate(example).tracks[0].effects[0].kind == "delay"

        async def call(**args):
            result = await server.call_tool("audio_effect_catalog", args)
            return result[1] if isinstance(result, tuple) else json.loads(result[0].text)

        items = (await call())["effects"]
        assert [item["kind"] for item in items] == sorted(KINDS)
        assert all("parameters" not in item for item in items)
        for query in ("hiss", "sibilance"):
            assert (await call(query=query))["effects"][0]["kind"] == "deesser"
        delay = await call(kind="delay")
        assert delay["units"]["delay_ms"] == "ms" and "mix" not in delay["automation"]
        assert delay["parameters"]["properties"]["delay_ms"]["anyOf"][0]["minimum"] == 1
        chorus = await call(kind="chorus")
        assert "mix" in chorus["automation"] and chorus["units"]["depth_ms"] == "ms"

    anyio.run(check)
