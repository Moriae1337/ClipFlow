"""Verify optional speech evidence without changing the selected source or word times."""

import json
import subprocess

import numpy as np
import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.editing.dialogue.line_placement import find_lines
from clipflow.source.catalog.catalog_cache import fingerprint_source
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.dialogue import speech_levels
from clipflow.source.dialogue.transcript_store import save_transcript


@pytest.fixture
def source(tmp_path):
    video = tmp_path / "sample.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=s=160x90:d=6",
        "-f", "lavfi", "-i", "anoisesrc=r=16000:d=6:seed=25", "-c:v", "libx264",
        "-af", "volume=enable='between(t,2.5,3.5)':volume=0", "-c:a", "pcm_s16le", str(video),
    ], check=True)
    catalog = tmp_path / "catalog.sqlite3"
    speech = SpeechAnalysis(file_path=str(video), duration=6, segments=[dict(
        text="Still here", start=2, end=4, words=[
            dict(word="Still", start=2, end=2.25), dict(word="here", start=3.6, end=4),
        ],
    )])
    with SourceCatalog(catalog) as db:
        save_transcript(db.connection, fingerprint_source(video), speech)
    return video, catalog


def test_activity_clock_and_word_levels(source, monkeypatch):
    video, catalog = source
    args = dict(catalog=catalog, selections=[dict(segments=[0], padding=[0, 0])], include_details=True)
    original = find_lines(video, 0, 5, **args)
    monkeypatch.setattr(speech_levels, "_activity", lambda samples: [
        dict(start=14400, end=24000), dict(start=40000, end=49600),
    ])
    result = find_lines(video, 0, 5, inspect_audio=True, **args)
    report = result["selections"][0].pop("delivery")
    assert result == original
    assert report["speech_spans"] == [(1.9, 2.5), (3.5, 4.1)]
    assert report["gaps_between_speech"] == [(2.5, 3.5)]
    assert report["warnings"] == ["start_inside_detected_speech", "end_inside_detected_speech"]
    assert [w["index"] for w in report["words"]] == [0, 1]
    assert 2 <= report["words"][0]["levels"]["peak_window_start"] < 2.25
    assert speech_levels._levels(np.zeros(2048), 1)["rms_dbfs"] is None


def test_mcp_no_activity_does_not_invent_emotion_or_words(source, monkeypatch):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.agent.jobs import EditJobs
    from clipflow.core.workspace import Workspace
    from tests.helpers.operations_server import create_server

    video, catalog = source
    monkeypatch.setattr(speech_levels, "_activity", lambda samples: [])
    jobs = EditJobs(Workspace(video.parent))

    async def run():
        server = create_server(jobs)
        reply = await server.call_tool("find_lines", dict(
            video=video.name, catalog_path=catalog.name, inspect_audio=True,
            selections=[dict(segments=[0], word_range=[1, 2]), dict(source=[2.8, 3.1])],
        ))
        rows = reply[0] if isinstance(reply, tuple) else reply
        word, manual = json.loads(rows[0].text)["selections"]
        assert word["delivery"]["words"][0]["index"] == 1
        assert manual["delivery"]["warnings"] == ["no_speech_detected"]
        assert manual["delivery"]["words"] == []

    try:
        anyio.run(run)
    finally:
        jobs.close()


@pytest.mark.parametrize("spans", [[dict(duration=31)]])
def test_inspection_budget_precedes_media_read(spans):
    with pytest.raises(ValueError, match="inspect_audio"):
        speech_levels.inspect_delivery(None, None, [], spans)
