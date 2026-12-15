"""Verify prepared transcript binding and local speaker evidence through MCP."""

import json
from pathlib import Path

import pytest

from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.store import save_transcript


def test_review_speakers_mcp(tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    video = tmp_path / "scene.mkv"
    video.write_bytes(b"fingerprint only")
    key = fingerprint_source(video)
    transcript = SpeechAnalysis(file_path=str(video), duration=4, segments=[
        dict(text="Wait", start=0, end=1, words=[dict(word="Wait", start=0, end=1)]),
        dict(text="Here", start=2, end=3, words=[dict(word="Here", start=2, end=3)]),
    ])
    with SourceCatalog(tmp_path / "test.sqlite3") as db:
        revision = save_transcript(db.connection, key, transcript)
    turns = tmp_path / "turns.json"
    turns.write_text(json.dumps(dict(source_id=key, method="fixture", turns=[
        dict(start=0, end=1, speaker_id="a"), dict(start=2, end=3, speaker_id="b"),
    ])))
    jobs = EditJobs(Workspace(tmp_path))

    async def run():
        server = create_server(jobs)

        async def call(name, **options):
            result = await server.call_tool(name, dict(video=video.name, catalog_path="test.sqlite3", **options))
            blocks = result[0] if isinstance(result, tuple) else result
            return json.loads(blocks[0].text)

        for options, reason in [
            (dict(turns_path=turns.name, transcript_id="older"), "transcript_id"),
            (dict(turns_path="../other.json", transcript_id=revision), "inside"),
            (dict(turns_path=turns.name, transcript_id=revision, threshold=.4), "model settings"),
            (dict(transcript_id=revision), "both local ONNX"),
        ]:
            with pytest.raises(ToolError, match=reason):
                await call("review_speakers", **options)
        result = await call("review_speakers", transcript_id=revision, turns_path=turns.name)
        assert result["speakers"] == 2 and result["evidence"] == "retained"
        document = json.loads(Path(result["speaker_transcript"]).read_text())
        assert all(row["character_name"] is None for row in document["speaker_attribution"]["identities"])
        matched = await call("find_lines", include_details=True, search=dict(
            speaker_transcript=result["speaker_transcript"], speaker_id="b", transcript_id=revision))
        assert [r["line"] for r in matched["lines"]] == [1]
        assert matched["lines"][0]["words"][0]["speaker_ids"] == ["b"]

    try:
        anyio.run(run)
    finally:
        jobs.close()
