"""Offline import, cache, timing and cloud response boundaries."""

import base64
import json

import numpy as np
import pytest
import soundfile as sf

from clipflow.core.contracts.sound.speech import Narration
from clipflow.core.workspace import Workspace
from clipflow.sound import cloud_voices, narration
from clipflow.sound.narration import narrate


def _voice_sample(path):
    sf.write(path, np.ones(2400) * 0.1, 24000)
    return path


def test_python_voice_discovery_stays_offline_and_redacts_credentials(monkeypatch):
    monkeypatch.setattr(narration, "inventory", lambda: dict(default="Alice", voices=[{"name": "Alice", "id": "demo"}]))
    monkeypatch.setattr(cloud_voices, "_request", lambda *args: pytest.fail("Unexpected provider request"))
    monkeypatch.setenv("FISH_API_KEY", "private-test-value")
    result = narration.capabilities()
    assert result["windows"]["default"] == "Alice"
    assert result["cloud"]["fish"]["key_present"]
    assert "private-test-value" not in json.dumps(result)


def test_import_retimes_by_sample_and_checks_content(tmp_path):
    ws = Workspace(tmp_path)
    source = tmp_path / "voice.wav"
    sf.write(source, np.full(800, 0.25), 8000)
    request = Narration(provider="wav", phrases=[dict(wav="voice.wav", pause=0.2), dict(wav="voice.wav")])
    take = narrate(ws, request)
    a, b = take["phrases"]
    assert a["samples"] == 4800 and b["start"] == 0.3 and not b["words"]
    assert b["cached"] and a["path"] == b["path"]
    (tmp_path / a["path"]).write_bytes(b"damaged")
    assert not narrate(ws, request)["phrases"][0]["cached"]
    sf.write(source, np.full(800, 0.1), 8000)
    assert not narrate(ws, request)["phrases"][0]["cached"]
    with pytest.raises(ValueError, match="inside"):
        narrate(ws, Narration(provider="wav", phrases=[dict(wav="../voice.wav")]))


def test_provider_approval_and_word_clock(monkeypatch, tmp_path):
    wav = _voice_sample(tmp_path / "result.wav")
    encoded = base64.b64encode(wav.read_bytes()).decode()
    calls = []

    def fake(provider, host, path, headers, body=None):
        if body is None:
            assert path.startswith("/v2/voices")
            return b'{"voices":[{"voice_id":"demo","name":"Demo"}],"has_more":false}'
        calls.append((host, path, headers, body))
        if provider == "fish":
            return wav.read_bytes()
        if provider == "gemini":
            return json.dumps(
                dict(
                    status="completed",
                    steps=[dict(type="model_output", content=[dict(type="audio", data=encoded)])],
                )
            ).encode()
        return json.dumps(
            dict(
                audio_base64=encoded,
                alignment=dict(
                    characters=list("A b"),
                    character_start_times_seconds=[0, 0.03, 0.05],
                    character_end_times_seconds=[0.03, 0.05, 0.09],
                ),
            )
        ).encode()

    monkeypatch.setattr(cloud_voices, "_request", fake)
    ws = Workspace(tmp_path)
    args = dict(phrases=[dict(text="A b")], voice="demo", start=0.4)
    with pytest.raises(ValueError, match="approval"):
        Narration(provider="elevenlabs", allow_cloud="fish", **args)
    for name, key in [
        ("elevenlabs", "ELEVENLABS_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("fish", "FISH_API_KEY"),
    ]:
        monkeypatch.setenv(key, "secret-test-only")
        request = Narration(provider=name, allow_cloud=name, model="custom", **args)
        take = narrate(ws, request)
        assert "secret-test-only" not in json.dumps(take)
        phrase = take["phrases"][0]
        assert phrase["start"] == 0.4 and phrase["end"] == 0.5
        host, path, headers, body = calls[-1]
        if name == "elevenlabs":
            assert cloud_voices.eleven_voices()["voices"] == [dict(id="demo", name="Demo")]
            assert host == "api.elevenlabs.io" and path.endswith(
                "/demo/with-timestamps?output_format=wav_24000"
            )
            assert body["model_id"] == "custom" and phrase["words"][-1] == dict(
                text="b", start=0.05, end=0.09
            )
        elif name == "gemini":
            assert body["generation_config"]["speech_config"] == [dict(voice="demo")] and not phrase["words"]
        else:
            assert headers["model"] == "custom" and body["reference_id"] == "demo" and not phrase["words"]


def test_cloud_error_has_no_credentials_or_response_body(monkeypatch):
    class Denied:
        status = 429

        def request(self, *args):
            pass

        def getresponse(self):
            return self

        def close(self):
            pass

    monkeypatch.setattr(cloud_voices, "HTTPSConnection", lambda *a, **kw: Denied())
    monkeypatch.setenv("ELEVENLABS_API_KEY", "private-value")
    with pytest.raises(ValueError, match="429") as err:
        cloud_voices.speak("elevenlabs", "some text", "test", "custom")
    assert "private-value" not in str(err.value)


def test_compact_tools_keep_cloud_voices_out_of_local_calls(monkeypatch, tmp_path):
    import asyncio

    pytest.importorskip("mcp")
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.agent.mcp.server import create_server

    sent = []
    wav = _voice_sample(tmp_path / "result.wav")
    monkeypatch.setattr(cloud_voices, "_request", lambda *args: sent.append(args) or wav.read_bytes())
    monkeypatch.setenv("FISH_API_KEY", "secret-test-only")
    server = create_server(Workspace(tmp_path))

    def call(tool, request):
        result = asyncio.run(server.call_tool(tool, dict(action="narrate", options=dict(request=request))))
        return json.loads(result[0].text)

    speech = dict(provider="fish", allow_cloud="fish", voice="demo", phrases=[dict(text="Hello")])
    for request in (speech, json.dumps(speech)):
        with pytest.raises(ToolError, match="search_online"):
            call("prepare_audio", request)
    with pytest.raises(ToolError, match="approval"):
        call("search_online", dict(speech, allow_cloud=None))
    assert not sent
    take = call("search_online", speech)
    assert len(sent) == 1 and take["audio"]["tracks"][0]["role"] == "voice"
    assert call("prepare_audio", dict(provider="wav", phrases=[dict(wav="result.wav")]))["phrases"][0]["samples"] == 4800


def test_fish_inline_reference_and_streaming_header(monkeypatch, tmp_path):
    import msgpack

    path = _voice_sample(tmp_path / "sample.wav")
    raw = path.read_bytes()
    stream = raw[:4] + b"\xff" * 4 + raw[8:40] + b"\x00\xff\xff\xff" + raw[44:]
    assert cloud_voices._fish_wav(stream) == raw
    sent = []
    monkeypatch.setenv("FISH_API_KEY", "test")
    monkeypatch.setattr(cloud_voices, "_request", lambda *args: sent.append(args) or stream)
    args = dict(provider="fish", allow_cloud="fish", reference_wav=path.name,
                reference_text="Sample", phrases=[dict(text="Test")], reuse=True)
    for change in (dict(voice="id"), dict(reference_text=None), dict(provider="wav")):
        with pytest.raises(ValueError):
            Narration(**(args | change))
    for text in ("Sample", "Sample", "Updated"):
        narrate(Workspace(tmp_path), Narration(**(args | dict(reference_text=text))))
    assert len(sent) == 2
    item = msgpack.unpackb(sent[0][-1], raw=False)["references"][0]
    assert item["text"] == "Sample" and item["audio"].startswith(b"RIFF")


def test_fish_status_excludes_account_details(monkeypatch):
    from unittest.mock import Mock

    conn = Mock()
    monkeypatch.setattr(cloud_voices, "HTTPSConnection", lambda *args, **kwargs: conn)
    monkeypatch.setenv("FISH_API_KEY", "test")
    response = conn.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"credit": 123}'
    assert cloud_voices.check_fish() == dict(state="authenticated")
    response.status = 403
    assert cloud_voices.check_fish() == dict(state="forbidden", status=403)
    assert conn.request.call_args.args == ("GET", "/wallet/self/api-credit")
