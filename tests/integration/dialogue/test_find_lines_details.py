"""Compare opt-in line evidence with the actual single-line selection policy."""

import asyncio
import json
from pathlib import Path

import pytest

from clipflow.agent.project import revise_dialogue
from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.files import fingerprint_source
from clipflow.core.workspace import Workspace
from clipflow.editing.dialogue.line_placement import find_lines, line_spans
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


def test_python_revision_uses_selected_transcript_and_preserves_picture(source, tmp_path, monkeypatch):
    video, catalog, _, revision = source
    monkeypatch.setattr("clipflow.editing.dialogue.source_audio.muted_spans", lambda path: [])
    clip = dict(asset_path=str(video), source_start=0, source_end=12, timeline_start=0, timeline_end=12)
    plan = tmp_path / "cut.edit_plan.json"
    picture = dict(music_path=str(tmp_path / "bed.wav"), music_start=0, music_end=12, clips=[clip])
    plan.write_text(json.dumps(picture), encoding="utf8")
    ws = Workspace(tmp_path)
    line = dict(segments=[4], at_clip=0, transcript_id=revision)
    (tmp_path / "cut.check.json").write_text("invalid")
    (tmp_path / "cut.chapter.json").write_text("invalid")
    result = revise_dialogue(ws, plan.name, [line], catalog.name, include_words=True)
    assert json.loads(Path(result["words_path"]).read_text(encoding="utf8"))["transcript_id"] == revision
    next_plan = Path(result["plan"])
    assert not (next_plan.parent / "cut.check.json").exists()
    assert not (next_plan.parent / "cut.chapter.json").exists()
    assert next_plan != plan and next_plan.read_bytes() == plan.read_bytes()
    assert result["voices"][0]["text"] == "No words"
    assert result["voices"][0]["song_start"] == 0
    with pytest.raises(ValueError, match="unknown at_clip"):
        revise_dialogue(ws, plan.name, [dict(line, at_clip=1)], catalog.name)
    with pytest.raises(ValueError, match="transcript_id changed"):
        revise_dialogue(ws, plan.name, [dict(line, transcript_id="outdated")], catalog.name)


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
