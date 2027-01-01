import asyncio
import json

from clipflow.core.workspace import Workspace
from clipflow.sound.speech.transcripts import SpeechAnalysis


def test_lines_transcribe_once_on_demand(tmp_path, monkeypatch):
    from clipflow.agent.mcp.server import create_server

    video = tmp_path / "input/clip.mp4"
    video.parent.mkdir()
    video.write_bytes(b"source")
    calls = []

    def transcribe(path):
        calls.append(path)
        word = dict(word="Hello", start=0.2, end=0.8, probability=0.95)
        return SpeechAnalysis(file_path=str(path), duration=2,
                              segments=[dict(text="Hello", start=0.2, end=0.8, words=[word])])

    monkeypatch.setattr("clipflow.sound.speech.transcripts.transcribe_document", transcribe)
    server = create_server(Workspace(tmp_path))
    options = dict(video="input/clip.mp4", include_details=True, catalog_path="test.sqlite3")

    def request():
        reply = asyncio.run(server.call_tool("prepare_audio", dict(action="lines", options=options)))
        return json.loads(reply[0].text)

    first = request()
    second = request()
    assert first["transcript_id"] == second["transcript_id"]
    assert first["lines"] == second["lines"]
    assert first["lines"][0]["words"] == [dict(index=0, word="Hello", start=0.2, end=0.8)]
    moved = video.rename(video.with_name("renamed.mp4"))
    options["video"] = "input/renamed.mp4"
    assert request()["transcript_id"] == first["transcript_id"]
    assert calls == [video]
    assert not list(tmp_path.rglob("cf-speech-*.json"))
    moved.write_bytes(b"new source")
    assert request()["transcript_id"] != first["transcript_id"]
    assert calls == [video, moved]
