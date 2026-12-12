"""Compare opt-in line evidence with the actual single-line selection policy."""

import json

import pytest

from clipflow.application.editing.agent_cut import find_lines, line_spans
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.store import save_transcript


@pytest.fixture
def source(tmp_path):
    def row(text, start, gap=0.5, probability=0.9):
        words = [
            dict(word=w, start=start + s, end=start + s + 0.25, probability=probability)
            for w, s in zip(text.split(), (0, gap))
        ]
        return dict(text=text, start=start, end=words[-1]["end"], words=words)

    video = tmp_path / "source.mp4"
    video.write_bytes(b"identity only")
    catalog = tmp_path / "catalog.sqlite3"
    analysis = SpeechAnalysis(
        file_path=video.name,
        duration=12,
        segments=[
            row("Low confidence", 1, probability=0.1),
            dict(text=" ", start=1.8, end=1.81),
            row("Big gap", 2, gap=3),
            row("abcabcabc", 6),
            dict(text="No words", start=8, end=9),
            row("End", 11.7),
        ],
    )
    with SourceCatalog(catalog) as database:
        revision = save_transcript(database.connection, fingerprint_source(video), analysis)
    return video, catalog, analysis, revision


def test_explicit_evidence_matches_placement(source):
    video, catalog, analysis, revision = source
    basic = find_lines(video, 0, 12, catalog=catalog)
    assert basic == find_lines(video, 0, 12, catalog=catalog, include_details=False)
    assert set(basic) == {"range", "lines"}
    assert all(set(r) == {"line", "start", "end", "text", "reliable"} for r in basic["lines"])
    evidence = find_lines(video, 0, 12, catalog=catalog, include_details=True)
    assert evidence["transcript_id"] == revision
    rows = evidence["lines"]
    assert [r["line"] for r in rows] == [0, 2, 3, 4, 5]
    assert [r["unreliable_reason"] for r in rows] == [
        "low_confidence",
        "broken_timing",
        "repetition_loop",
        None,
        None,
    ]
    assert [r["timing_basis"] for r in rows] == ["words", "words", "words", "segment", "words"]
    assert rows[0]["single_line"] == {"source_start": 0.88, "source_end": 1.95, "duration": 1.07}
    assert rows[-1]["single_line"]["source_end"] == 12
    for original, row in zip(basic["lines"], rows):
        assert {key: row[key] for key in original} == original
        span = line_spans(analysis, [dict(segments=[row["line"]], at_clip=1)])[0]
        for key, value in row["single_line"].items():
            assert value == pytest.approx(span[key], abs=1e-6)
    assert find_lines(video, 9, 11, catalog=catalog, include_details=True)["lines"] == []


def test_mcp_details_are_optional(tmp_path, source):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    video, catalog, _, revision = source

    async def run():
        jobs = EditJobs(Workspace(tmp_path))
        try:
            server = create_server(jobs)
            tool = next(t for t in await server.list_tools() if t.name == "find_lines")
            assert tool.inputSchema["properties"]["include_details"]["default"] is False
            args = dict(video=video.name, catalog_path=catalog.name, start=1.1, end=1.2)
            for extra in ({}, {"include_details": True}):
                reply = await server.call_tool("find_lines", {**args, **extra})
                content = reply[0] if isinstance(reply, tuple) else reply
                result = json.loads(content[0].text)
                assert result.get("transcript_id") == (revision if extra else None)
                assert [r["line"] for r in result["lines"]] == [0]
                assert ("single_line" in result["lines"][0]) == bool(extra)
            selection = dict(segments=[0], word_range=[1, 2], padding=[.1, .15])
            reply = await server.call_tool("find_lines", dict(args, selections=[selection]))
            content = reply[0] if isinstance(reply, tuple) else reply
            selected, = json.loads(content[0].text)["selections"]
            assert selected["source_start"] == pytest.approx(1.4) and selected["source_end"] == pytest.approx(1.9)
            assert selected["text"] == "confidence"
        finally:
            jobs.close()

    anyio.run(run)
