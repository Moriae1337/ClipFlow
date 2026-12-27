"""Check dry source audition through the public tool."""

import asyncio
import base64
import json
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.editing.review.compact_candidates import SourceComparison

pytest.importorskip("mcp")


def test_dry_audio_order_gain_and_reuse(tmp_path, monkeypatch):
    calls = []

    def bandit(x):
        calls.append("bandit")
        return dict(speech=x / 2, effects=x / 4)

    def demucs(x):
        calls.append("demucs")
        return x / 8

    monkeypatch.setattr("clipflow.sound.bandit.BanditEffectsSeparator", lambda: SimpleNamespace(stems=bandit))
    monkeypatch.setattr("clipflow.source.dialogue.demucs.DemucsDialogueSeparator", lambda: SimpleNamespace(vocals=demucs))
    server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))

    def audition(stems, level):
        sf.write(tmp_path / "input.wav", np.full((44100, 2), level), 44100)
        options = dict(path="input.wav", start=0.25, end=0.75, stems=stems)
        parts = asyncio.run(server.call_tool("prepare_audio", dict(action="compare", options=options)))
        report = json.loads(parts[0].text)
        assert report["stem_origin"] == 0.25 and report["levels"] == "source_gain"
        assert report["listening"] == "not_verified"
        assert [p.text for p in parts[1::2]] == ["original", *stems]
        scale = dict(original=1, speech=0.5, effects=0.25, demucs_vocals=0.125)
        assert list(report["stems"]) == ["original", *stems]
        assert "takes" not in report
        for name, audio in zip(report["stems"], parts[2::2], strict=True):
            assert (tmp_path / report["stems"][name]).is_file()
            data, rate = sf.read(BytesIO(base64.b64decode(audio.data)))
            assert len(data) == rate // 2
            np.testing.assert_allclose(data[100:-100], level * scale[name], atol=0.0001)

    audition(["demucs_vocals"], 0.5)
    assert calls == ["demucs"]
    audition(["demucs_vocals", "speech"], 0.5)
    assert calls == ["demucs", "bandit"]
    audition(["effects"], 0.25)
    assert calls == ["demucs", "bandit", "bandit"]


def test_invalid_dry_comparison(subtests):
    for options in (
        dict(stems=[]), dict(stems=["effects", "effects"]), dict(stems=["unknown"]),
        *(dict(stems=["speech"], **{key: value}) for key, value in
          dict(model="both", environment=False, bed="bed.wav", bed_start=0).items()),
    ):
        with subtests.test(options=options), pytest.raises(ValueError):
            SourceComparison(path="input.wav", start=0, end=1, **options)
