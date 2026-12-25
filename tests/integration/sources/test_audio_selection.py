"""Verify explicit stream selection through the public editing interfaces."""

import json
import subprocess

import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.workspace import Workspace
from clipflow.editing.dialogue.line_placement import find_lines
from clipflow.editing.review.source_look import muted_spans
from clipflow.source.catalog.catalog_cache import fingerprint_source
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.dialogue.transcript_store import save_transcript
from clipflow.source.inventory import select_source_audio


@pytest.fixture
def media(tmp_path):
    path = tmp_path / "tracks.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=s=160x90:r=25:d=4",
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=4",
        "-itsoffset", "0.5", "-f", "lavfi", "-i", "anoisesrc=r=44100:d=2:seed=4",
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "2:a",
        "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=ukr",
        "-metadata:s:a:2", "language=ukr", "-disposition:a:0", "0",
        "-disposition:a:1", "default", "-disposition:a:2", "comment",
        "-c:v", "libx264", "-c:a", "pcm_s16le", str(path),
    ], check=True)
    return Workspace(tmp_path), path


def test_selected_audio_preserves_start_and_revision_scope(media):
    import numpy as np

    workspace, path = media
    inventory = select_source_audio(workspace, path.name)
    assert inventory["streams"][1]["default"]
    assert not (workspace.root / "output").exists()
    assert muted_spans(path) == [(0, 4)]
    result = select_source_audio(workspace, path.name, audio_index=1, source_id=inventory["source_id"])
    selected = workspace.root / result["video"]
    assert json.loads((workspace.root / result["manifest"]).read_text()) == result
    assert result["video_id"] == fingerprint_source(selected)
    assert result["video_id"] == select_source_audio(workspace, path.name, audio_index=1)["video_id"]
    assert muted_spans(selected) == []
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(selected),
                                   "-map", "0:a:0", "-ar", "8000", "-f", "s16le", "-"])
    audio = np.frombuffer(raw, dtype="<i2")
    assert not audio[:3900].any() and audio[4100:5000].any()
    assert abs(len(audio) - 20000) < 10
    other = select_source_audio(workspace, path.name, audio_index=2)
    assert other["video_id"] != result["video_id"]
    catalog = workspace.root / "db.sqlite3"
    with SourceCatalog(catalog) as db:
        revision = save_transcript(db.connection, result["video_id"], SpeechAnalysis(
            file_path=str(selected), duration=2.5, segments=[dict(text="Test", start=.5, end=1)]))
    assert find_lines(selected, 0, 2, catalog=catalog, include_details=True)["transcript_id"] == revision
    for source in (path, workspace.root / other["video"]):
        with pytest.raises(ValueError, match="no transcript"):
            find_lines(source, 0, 2, catalog=catalog)


@pytest.mark.parametrize("options", [
        dict(language="ukr"),
        dict(audio_index=True),
        dict(audio_index=0, language="eng"),
        dict(source_id="stale", audio_index=0),
    ])
def test_no_silent_substitution(media, options):
    workspace, path = media
    with pytest.raises(ValueError):
        select_source_audio(workspace, path.name, **options)
    assert not (workspace.root / "output").exists()


def test_select_source_audio_mcp(media):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.agent.jobs import EditJobs
    from tests.helpers.operations_server import create_server

    workspace, path = media
    jobs = EditJobs(workspace)

    async def run():
        server = create_server(jobs)
        reply = await server.call_tool("select_source_audio", dict(video=path.name, language="ENG"))
        rows = reply[0] if isinstance(reply, tuple) else reply
        result = json.loads(rows[0].text)
        assert result["selected"]["audio_index"] == 0
        assert muted_spans(workspace.root / result["video"]) == [(0, 4)]

    try:
        anyio.run(run)
    finally:
        jobs.close()
