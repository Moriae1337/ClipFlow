"""Rank original lines through the MCP selection path."""

import json

import pytest

from clipflow.application.editing.agent_cut import find_lines
from clipflow.application.editing.line_search import LineSearch
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.speakers import attribute_speech
from clipflow.dialogue.store import save_transcript


@pytest.fixture
def source(tmp_path):
    video = tmp_path / "sample.mkv"
    video.write_bytes(b"source fingerprint")
    catalog = tmp_path / "library.sqlite3"
    analysis = SpeechAnalysis(file_path=str(video), duration=15, language="en", segments=[
        dict(text=text, start=i * 2 + .5, end=i * 2 + 1)
        for i, text in enumerate(["Wait here", "Open the door", "A storm", "Wait here", "Stay safe"])
    ])
    key = fingerprint_source(video)
    with SourceCatalog(catalog) as db:
        revision = save_transcript(db.connection, key, analysis)
    return video, catalog, analysis, revision


def test_filtered_hits_keep_original_indexes_and_padded_duration(source):
    video, catalog, _, revision = source
    result = find_lines(video, 5, 8, catalog=catalog, include_details=True,
                        search=LineSearch(query="WAIT", limit=1, context=True))
    row, = result["lines"]
    assert row["line"] == 3 and row["context"]["match_segment_indexes"] == [3]
    assert 4 in row["context"]["context_segment_indexes"]
    assert result["transcript_id"] == revision
    for delta, count in [(0, 1), (-.001, 0)]:
        search = LineSearch(query="wait", max_duration=row["single_line"]["duration"] + delta)
        assert find_lines(video, 5, 8, catalog=catalog, search=search)["total"] == count
    with pytest.raises(ValueError, match="transcript_id"):
        find_lines(video, 0, 10, catalog=catalog, search=LineSearch(transcript_id="old"))


def test_semantic_ranking_is_opt_in_and_keeps_tie_order(source, monkeypatch):
    import numpy as np

    from clipflow.application.editing import line_search

    video, catalog, _, _ = source

    class Encoder:
        def encode(self, texts):
            assert texts[0] == "entrance"
            return np.array([[1, 0] if t in ("entrance", "Open the door") else [0, 1] for t in texts])

    monkeypatch.setattr(line_search, "LocalTextEncoder", Encoder)
    result = find_lines(video, 0, 10, catalog=catalog,
                        search=LineSearch(query="entrance", mode="semantic", limit=3))
    assert [r["line"] for r in result["lines"]] == [1, 0, 2]
    assert result["lines"][0]["similarity"] == 1
    assert result["total"] == 5 and result["next_offset"] == 3
    filtered = LineSearch(query="entrance", mode="semantic", min_similarity=.5)
    assert find_lines(video, 0, 10, catalog=catalog, search=filtered)["total"] == 1
    with pytest.raises(ValueError, match="semantic"):
        LineSearch(query="entrance", min_similarity=.5)


def test_mcp_paging_and_speaker_scope(source, tmp_path):
    pytest.importorskip("mcp")
    import anyio
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    video, catalog, analysis, revision = source
    speakers = attribute_speech(analysis, fingerprint_source(video), [
        dict(start=0, end=10, speaker_id="a"), dict(start=6, end=7, speaker_id="b"),
    ], method="fixture")
    path = tmp_path / "voices.json"
    doc = dict(speaker_attribution=speakers.model_dump(mode="json"))
    path.write_text(json.dumps(doc))
    jobs = EditJobs(Workspace(tmp_path))

    async def run():
        server = create_server(jobs)

        async def search(**options):
            args = dict(video=video.name, catalog_path=catalog.name,
                        search=dict(query="wait", limit=1, **options))
            reply = await server.call_tool("find_lines", args)
            rows = reply[0] if isinstance(reply, tuple) else reply
            return json.loads(rows[0].text)

        first = await search()
        assert first["total"] == 2 and first["next_offset"] == 1
        second = await search(offset=first["next_offset"], transcript_id=revision)
        assert second["lines"][0]["line"] == 3 and second["next_offset"] is None
        chosen = await search(speaker_transcript=path.name, speaker_id="a")
        assert chosen["total"] == 1 and chosen["lines"][0]["line"] == 0
        assert chosen["lines"][0]["speaker_status"] == "assigned"
        doc["speaker_attribution"]["source_id"] = "changed"
        path.write_text(json.dumps(doc))
        with pytest.raises(ToolError, match="source or transcript changed"):
            await search(speaker_transcript=path.name)
        with pytest.raises(ToolError, match="inside the configured workspace"):
            await search(speaker_transcript="../outside.json")

    try:
        anyio.run(run)
    finally:
        jobs.close()


@pytest.mark.parametrize("query,expected", [
    ("пам'ятаю", [0]), ("Я   ПАМʼЯТАЮ", [0]), ("開けて", [1]), ("do not go", [2]),
    ("do go", []), ("go not do", []), ("missing", []),
])
def test_literal_search_preserves_negation_and_unspaced_text(source, query, expected):
    video, catalog, analysis, _ = source
    for segment, text in zip(analysis.segments, ["Я пам’ятаю", "ドアを開けてください", "Do not go."]):
        segment.text = text
    with SourceCatalog(catalog) as db:
        save_transcript(db.connection, fingerprint_source(video), analysis)
    result = find_lines(video, 0, 10, catalog=catalog, search=LineSearch(query=query, mode="literal"))
    assert [r["line"] for r in result["lines"]] == expected


def test_mixed_speaker_word_evidence_preserves_overlap(source, tmp_path):
    video, catalog, analysis, _ = source
    from clipflow.contracts.speech import WordTimestamp

    analysis.segments[0].words = [
        WordTimestamp(word="Wait", start=.5, end=.7), WordTimestamp(word="here", start=.75, end=1),
    ]
    key = fingerprint_source(video)
    with SourceCatalog(catalog) as db:
        save_transcript(db.connection, key, analysis)
    speakers = attribute_speech(analysis, key, [
        dict(start=.5, end=.9, speaker_id="a"), dict(start=.75, end=1, speaker_id="b"),
    ], method="fixture")
    path = tmp_path / "voice-turns.json"
    path.write_text(json.dumps(dict(speaker_attribution=speakers.model_dump(mode="json"))))
    search = LineSearch(speaker_transcript=str(path))
    row, = find_lines(video, 0, 1, catalog=catalog, search=search, include_details=True)["lines"]
    assert row["speaker_status"] == "overlap"
    assert [w["speaker_status"] for w in row["words"]] == ["assigned", "overlap"]
    assert row["words"][1]["speaker_ids"] == ["a", "b"]
