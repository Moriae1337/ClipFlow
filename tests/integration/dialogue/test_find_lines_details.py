"""Compare opt-in line evidence with the actual single-line selection policy."""

import asyncio
import json

import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.files import fingerprint_source
from clipflow.core.workspace import Workspace
from clipflow.editing.dialogue.line_placement import find_lines
from clipflow.sound.transcripts import open_transcripts, save_transcript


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
    with open_transcripts(catalog) as database:
        revision = save_transcript(database, fingerprint_source(video), analysis)
    return video, catalog, revision


def test_explicit_evidence_matches_selections(source):
    video, catalog, revision = source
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
    selections = [dict(segments=[row["line"]]) for row in rows]
    measured = find_lines(video, 0, 12, catalog=catalog, selections=selections)["selections"]
    for original, row, span in zip(basic["lines"], rows, measured, strict=True):
        assert {key: row[key] for key in original} == original
        for key, value in row["single_line"].items():
            assert value == pytest.approx(span[key], abs=1e-6)
    assert find_lines(video, 9, 11, catalog=catalog, include_details=True)["lines"] == []


def test_joined_segments_keep_the_tail_after_the_last_word(source: tuple) -> None:
    video, catalog, _ = source
    result = find_lines(video, 0, 12, catalog=catalog, selections=[dict(segments=[2, 3]), dict(segments=[4])])
    joined, single = result["selections"]
    assert joined["text"] == "Big gap abcabcabc"
    assert joined["source_end"] == 6.75
    assert single["source_end"] == 9.5


@pytest.mark.parametrize(("selection", "error"), [
    (dict(segments=[1, 6]), "not in the transcript"),
    (dict(segments="0"), "whole numbers"),
    (dict(source=[0, 2], segments=[0]), "source is exact"),
    (dict(source=[0, 15]), "inside the video"),
    (dict(source=[False, 1]), "nonnegative finite seconds"),
])
def test_invalid_selection(source: tuple, selection: dict, error: str) -> None:
    video, catalog, _ = source
    with pytest.raises(ValueError, match=error):
        find_lines(video, 0, 12, catalog=catalog, selections=[selection])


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

    monkeypatch.setattr("clipflow.sound.transcripts.transcribe_document", transcribe)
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


def test_transcription_rejects_source_changes(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"original")

    def transcribe(path):
        path.write_bytes(b"changed during transcription")
        return SpeechAnalysis(file_path=str(path), duration=2, segments=[])

    monkeypatch.setattr("clipflow.sound.transcripts.transcribe_document", transcribe)
    with pytest.raises(ValueError, match="Source changed"):
        find_lines(video, 0, 2, catalog=tmp_path / "catalog.sqlite3")
