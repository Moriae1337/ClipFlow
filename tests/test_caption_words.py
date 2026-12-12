"""Word timestamps belong to the chosen voice placement and catalog revision."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.application.editing import agent_cut
from clipflow.application.editing.caption_words import caption_words
from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp


def segment(*words, probability=1):
    return SpeechSegment(text=" ".join(w[0] for w in words) or "missing", start=0, end=140,
                         words=[WordTimestamp(word=w, start=a, end=b, probability=probability)
                                for w, a, b in words])


def speech(*segments):
    return SpeechAnalysis(file_path="v.mp4", duration=150, segments=list(segments))


def test_joined_segments_follow_delayed_voice_with_preroll_and_zero_length_word():
    transcript = speech(*[segment() for _ in range(15)], segment(("Three", 126.06, 126.5)),
                        segment(("My", 128.06, 128.38), ("kid", 128.38, 128.64), ("I", 129, 129)))
    voice = dict(line=0, at=13.565170068, source_start=125.94, source_end=130.46)
    result, = caption_words(transcript, [dict(segments=[15, 16])], [voice], 6.75, 27.85)
    first, _, kid, broken = result["words"]
    assert first["preview_start"] == 6.935
    assert kid == dict(segment=16, index=1, word="kid", source_start=128.38, source_end=128.64,
                       preview_start=9.255, preview_end=9.515, warnings=[])
    assert broken["preview_start"] == broken["preview_end"]
    assert "zero_duration" in broken["warnings"]


def test_report_missing_unreliable_clipped_and_overlapping_without_inventing_lengths():
    transcript = speech(segment(), segment((" ", 1, 1.4), ("tail", 1.7, 2.3), ("outside", 2.5, 3),
                                            probability=0.01), segment(("ok", 5, 5.1)))
    rows = caption_words(transcript, [dict(segments=[0, 1]), dict(segments=[2])],
                         [dict(line=0, at=4, source_start=1.2, source_end=3),
                          dict(line=1, at=4.3, source_start=5, source_end=5.1)], 4, 4.8)
    assert all("overlapping_voices" in row["word_warnings"] for row in rows)
    assert {"missing_words:0", "truncated_voice"} <= set(rows[0]["word_warnings"])
    blank, tail, outside = rows[0]["words"]
    assert {"empty_word", "clipped_word", "unreliable_segment"} <= set(blank["warnings"])
    assert blank["preview_start"] == 0 and tail["preview_end"] == .8
    assert outside["preview_start"] is outside["preview_end"] is None
    assert "outside_voice" in outside["warnings"]
    assert rows[1]["words"][0]["preview_start"] == .3


@pytest.fixture
def setup_cut(tmp_path, monkeypatch):
    import clipflow.catalog as catalog
    from clipflow.application import steps
    from clipflow.dialogue import store

    shot = dict(shot_id="aaaaaaaa1", candidate=dict(source_start=0, source_end=6, file_path="v.mp4"))
    db = SimpleNamespace(connection=object(), get_source_analysis=lambda *_: dict(shots=[shot]))
    monkeypatch.setattr(catalog, "SourceCatalog", lambda path: nullcontext(db))
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    revisions = {"v1": speech(segment(("hello", 10.2, 10.5)))}
    monkeypatch.setattr(store, "latest_transcript_id", lambda *_: next(reversed(revisions)))
    monkeypatch.setattr(store, "get_transcript", lambda _, revision: revisions[revision])
    monkeypatch.setattr(agent_cut, "line_spans", lambda analysis, lines: [
        dict(line=0, at_clip=lines[0]["at_clip"], text="hello", source_start=10, source_end=11, duration=1)
    ])
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda spans: [])
    monkeypatch.setattr(agent_cut, "clear_edges", lambda clip, *args: (clip, None))
    monkeypatch.setattr(agent_cut, "muted_spans", lambda video: [])

    def free_edit(video, shots, audio, output, **kwargs):
        speed = kwargs.get("speeds", [1])[0]
        clip = dict(asset_path=str(video), source_start=0, source_end=2 * speed,
                    speed=speed, timeline_start=3, timeline_end=5)
        path = output.with_suffix(".edit_plan.json")
        path.write_text(json.dumps(dict(music_start=3, music_end=5, clips=[clip])))
        return dict(plan=str(path))

    monkeypatch.setattr(steps, "free_edit", free_edit)
    chapter = dict(needs=["reaction"], source=[0, 15], moments=[
        dict(shot="aaaaaaaa", saw="reaction", line=[0])])

    def run(name, **options):
        return agent_cut.try_cut("v.mp4", None, "a.mp3", tmp_path / (name + ".mp4"), music_start=3,
                                 duration=2, catalog=tmp_path / "db", chapter=chapter, **options)
    return run, revisions, chapter


def test_omitted_false_and_inherited_voice_over_slow_picture(setup_cut, tmp_path):
    run, revisions, _ = setup_cut
    default = run("default")
    disabled = run("disabled", include_words=False)
    assert default.pop("plan") and disabled.pop("plan")
    assert default == disabled
    assert "word_time_basis" not in default and "words" not in default["voices"][0]
    assert not list(tmp_path.glob("*.words.json"))
    for speed in (1, .5):
        result = run(f"speed-{speed}", include_words=True, speeds=[speed])
        assert result["clips"][0]["speed"] == speed
        assert result["voices"][0]["words"][0]["preview_start"] == .2
    path = Path(result["words_path"])
    revisions["v2"] = speech(segment(("other", 10.4, 10.7)))
    newer = run("new", include_words=True)
    assert newer["transcript_id"] == "v2"
    saved = json.loads(path.read_text(encoding="utf8"))
    assert saved["transcript_id"] == "v1" and saved["plan"] == result["plan"]
    assert saved["voices"] == result["voices"]


@pytest.mark.parametrize("options, voiced", [({}, False), ({"own_lines": False}, False), ({"own_lines": True}, True)])
def test_automatic_lines_require_consent(setup_cut, monkeypatch, options, voiced):
    run, _, _ = setup_cut

    def findings(clips, spans, voices, spoken):
        return ([], []) if voices else (["Missing voice"], [dict(segments=[0], at_clip=0)])

    monkeypatch.setattr(agent_cut, "cut_findings", findings)
    result = run("choice", lines=[], include_words=True, **options)
    assert bool(result["voices"]) is voiced
    assert ("Missing voice" in result["problems"]) is not voiced


@pytest.mark.parametrize("accept", [True, False])
def test_only_chosen_attempt_publishes_word_snapshot(setup_cut, tmp_path, monkeypatch, accept):
    run, revisions, _ = setup_cut

    def findings(clips, spans, voices, spoken):
        if not voices:
            revisions["v2"] = speech(segment(("later", 10.3, 10.6)))
            return ["Missing voice"], [dict(segments=[0], at_clip=0)]
        return ([] if accept else ["new problem"]), []

    monkeypatch.setattr(agent_cut, "cut_findings", findings)
    result = run("choice", lines=[], include_words=True, own_lines=True)
    expected = "choice-voiced" if accept else "choice"
    assert Path(result["plan"]).name == expected + ".edit_plan.json"
    assert list(tmp_path.glob("*.words.json")) == [tmp_path / (expected + ".words.json")]
    assert result["transcript_id"] == "v1"
    if accept:
        assert result["voices"][0]["words"][0]["word"] == "hello"
    else:
        assert result["voices"] == []


def test_mcp_forwards_words_through_jobs(setup_cut, tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import anyio
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    run, _, chapter = setup_cut
    for file in ("a.mp3", "v.mp4"):
        (tmp_path / file).touch()
    jobs = EditJobs(Workspace(tmp_path))
    monkeypatch.setattr(jobs, "_planned_chapter", lambda *_: chapter)
    monkeypatch.setattr(jobs, "_looked", lambda *_: None)

    async def check():
        server = create_server(jobs)
        tool = next(t for t in await server.list_tools() if t.name == "try_cut")
        assert tool.inputSchema["properties"]["include_words"]["default"] is False
        for options in ({}, dict(include_words=False), dict(include_words=True)):
            answer = await server.call_tool("try_cut", dict(video="v.mp4", audio="a.mp3",
                                                           music_start=3, duration=2, **options))
            blocks = answer[0] if isinstance(answer, tuple) else answer
            result = json.loads(blocks[0].text)
            if options.get("include_words"):
                assert result["word_time_basis"] == "preview_seconds"
                assert result["voices"][0]["words"][0]["preview_start"] == .2
                assert Path(result["words_path"]).is_file()
            else:
                assert "words_path" not in result and "words" not in result["voices"][0]
        cases = [{}, {"lines": None}, {"lines": []}, {"lines": [{"segments": [0], "at_clip": 0}]}]
        for index, options in enumerate(cases):
            direct = run(f"direct-{index}", include_words=True, **options)
            answer = await server.call_tool("try_cut", dict(video="v.mp4", audio="a.mp3", music_start=3,
                                                           duration=2, include_words=True, **options))
            blocks = answer[0] if isinstance(answer, tuple) else answer
            result = json.loads(blocks[0].text)
            assert len(direct["voices"]) == (0 if options.get("lines") == [] else 1)
            assert result["voices"] == direct["voices"]
            assert json.loads(Path(result["words_path"]).read_text(encoding="utf8"))["voices"] == direct["voices"]
    try:
        anyio.run(check)
    finally:
        jobs.close()
