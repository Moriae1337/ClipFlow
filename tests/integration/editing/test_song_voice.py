"""A song with dialogue first picks one voice story for the whole song; no usable voice never stops it."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.integration.editing.test_block_map import indexed  # noqa: F401
from tests.integration.editing.test_song_edit import run, song as song

BLOCKS = dict(source_id="src", analysis_id="an", block_seconds=30.0,
              blocks=[dict(index=i, start=i * 30.0, end=i * 30.0 + 30, summary="s") for i in range(10)])


@pytest.fixture
def voice(tmp_path, monkeypatch):
    """Patch transcription and both model reviews; the story orders lines unlike the source."""
    import clipflow.application.dialogue_reviews as reviews
    import clipflow.application.dialogue_story_reviews as story_reviews
    import clipflow.application.editing.dialogue_generation as generation
    import clipflow.catalog as catalog
    import clipflow.contracts.speech as speech
    import clipflow.dialogue.preparation.validation as validation
    import clipflow.dialogue.store as store
    import clipflow.music as music

    seen = SimpleNamespace(retrieval=None, overview=None, moments=2, stories=None)
    monkeypatch.setattr(music, "analyze_music_with_activity",
                        lambda path: SimpleNamespace(music=SimpleNamespace(duration=120.0)))
    monkeypatch.setattr(generation, "measure_dialogue_music_window", lambda *a, **k: dict(music_context={}))
    def transcribe(*a, cache_dir, **k):
        seen.cache_dir = cache_dir
        return {"segments": []}

    monkeypatch.setattr(generation, "load_or_transcribe_dialogue_document", transcribe)
    monkeypatch.setattr(speech.SpeechAnalysis, "model_validate", classmethod(lambda cls, d: "analysis"))
    monkeypatch.setattr(validation, "validate_transcript", lambda a: None)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda path: "src")

    class Catalog:
        def __init__(self, path): self.connection = None
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(store, "save_transcript", lambda *a: "src:t")
    options = [dict(cue_id="a", text="First.", source_start=40.0, source_end=42.0),
               dict(cue_id="b", text="Second.", source_start=250.0, source_end=253.0),
               dict(cue_id="long", text="A long exchange.", source_start=500.0, source_end=531.4)]

    def review(video, analysis, output, **kw):
        seen.retrieval, seen.max_duration = kw["retrieval"], kw["max_duration"]
        path = Path(output) / "moments.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(moments=[dict(option=o) for o in options])), encoding="utf-8")
        return dict(status="review_ready", moment_count=seen.moments, report=str(path))

    def story(report, brief, output, **kw):
        seen.overview = kw["overview_context"]
        path = Path(output) / "story.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(moments=[dict(option=o) for o in options], stories=seen.stories or [
            dict(proposal=dict(beats=[dict(cue_id="b"), dict(cue_id="a")]))])), encoding="utf-8")
        return dict(status="review_ready", report=str(path))

    monkeypatch.setattr(reviews, "build_dialogue_review", review)
    monkeypatch.setattr(story_reviews, "build_dialogue_story_review", story)
    return seen


def choose(tmp_path, **kw):
    from clipflow.application.editing.song_voice import song_voice_story

    return song_voice_story("v.mp4", "a.mp3", tmp_path / "c.sqlite3", "Brief", BLOCKS, provider=object(),
                            directory=tmp_path / "voice", **kw)


def test_lines_follow_the_story_order_with_their_block(tmp_path, voice):
    result = choose(tmp_path)
    assert result["status"] == "ready"
    assert [(l["cue_id"], l["block_index"]) for l in result["lines"]] == [("b", 8), ("a", 1)]
    # Like a short edit, the whole 120 s song is the default ceiling; the story chooses how much voice.
    assert result["voice_budget_seconds"] == 120.0 and voice.retrieval["voice_budget_source"] == "default_edit_length"
    # One transcript per source: cached beside the catalog, written once for the voiced chapters.
    assert voice.cache_dir == (tmp_path / "speech-cache").resolve()
    assert json.loads(Path(result["transcript"]).read_text(encoding="utf-8")) == {"segments": []}
    assert json.loads(Path(result["path"]).read_text(encoding="utf-8"))["lines"] == result["lines"]
    assert len(voice.overview["blocks"]) == 10


def test_an_explicit_budget_is_kept(tmp_path, voice):
    result = choose(tmp_path, voice_budget_seconds=12.0)
    assert result["voice_budget_seconds"] == 12.0 and voice.retrieval["voice_budget_source"] == "explicit"
    # The song budget reaches the line search uncut.
    assert voice.max_duration == 12.0


def story_of(*cues):
    return dict(proposal=dict(beats=[dict(cue_id=c) for c in cues]))


def test_a_story_with_a_line_longer_than_a_chapter_gives_way_to_the_next(tmp_path, voice):
    # Live 4d64: the best story opened on a 31.4 s exchange; no chapter holds more than 30 s.
    voice.stories = [story_of("long", "a"), story_of("b", "a")]
    assert [l["cue_id"] for l in choose(tmp_path)["lines"]] == ["b", "a"]


def test_when_every_story_has_a_long_line_only_that_line_is_left_out(tmp_path, voice):
    voice.stories = [story_of("long", "a"), story_of("b", "long")]
    assert [l["cue_id"] for l in choose(tmp_path)["lines"]] == ["a"]
    voice.stories = [story_of("long")]
    result = choose(tmp_path / "again")
    assert (result["status"], result["stage"]) == ("no_usable_voice", "line_length")


def test_no_moments_means_no_usable_voice(tmp_path, voice):
    voice.moments = 0
    assert choose(tmp_path) == dict(status="no_usable_voice", stage="moments",
                                    path=str(tmp_path / "voice" / "song.voice.json"))


def test_no_usable_voice_never_stops_the_song(song, monkeypatch):
    from clipflow.application.editing import song_voice

    asked = []
    monkeypatch.setattr(song_voice, "song_voice_story", lambda *a, **k: asked.append(k) or dict(
        status="no_usable_voice", stage="stories", path="voice.json"))
    result = run(song, dialogue=True, voice_budget_seconds=10.0)
    assert asked[0]["voice_budget_seconds"] == 10.0
    assert result["voice_story"] == "voice.json" and result["chapters"]


def test_without_dialogue_no_voice_is_chosen(song, monkeypatch):
    from clipflow.application.editing import song_voice

    monkeypatch.setattr(song_voice, "song_voice_story", lambda *a, **k: pytest.fail("voice was chosen"))
    assert run(song)["voice_story"] is None


def test_song_job_carries_dialogue_to_the_operation(tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "a.mp3").write_bytes(b"a")
    seen = []

    class Operations:
        def song(self, job, progress, **kw):
            seen.append((job.dialogue_enabled, job.voice_budget_seconds))
            return "plan", dict(plan="p.json", preview="song.mp4")

    jobs = EditJobs(Workspace(tmp_path), operations=Operations())
    try:
        with pytest.raises(ValueError, match="voice_budget_seconds needs dialogue"):
            jobs.start_song_edit("v.mp4", "a.mp3", "Brief", voice_budget_seconds=10.0)
        job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief", dialogue=True, voice_budget_seconds=10.0)["job_id"]
        deadline = time.monotonic() + 10
        while jobs.status(job_id)["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert jobs.status(job_id)["state"] == "completed"
        assert seen == [(True, 10.0)]
    finally:
        jobs.close()


def test_the_voice_story_runs_alone_as_a_step(tmp_path, monkeypatch):
    from clipflow.application import steps
    from clipflow.application.editing import song_voice

    (tmp_path / "block_map.json").write_text(json.dumps(BLOCKS), encoding="utf-8")
    asked = []
    monkeypatch.setattr(song_voice, "song_voice_story", lambda *a, **k: asked.append((a, k)) or dict(
        status="ready", path="voice/song.voice.json"))
    assert "voice_story" in [s["step"] for s in steps.list_steps()]
    result = steps.run_step("voice_story", dict(video="v.mp4", audio="a.mp3", brief="Brief",
                                                block_map=str(tmp_path / "block_map.json"),
                                                voice_budget_seconds="40"),
                            tmp_path / "run" / "voice_story.json", provider=object())
    assert result == dict(step="voice_story", voice_story="voice/song.voice.json", status="ready")
    args, kw = asked[0]
    assert args[4] == BLOCKS and kw["voice_budget_seconds"] == 40.0 and kw["episode_map"] is None
    assert kw["directory"] == tmp_path / "run" / "voice"


SONG_STORY = dict(source_id="src", moments=[
    dict(option=dict(cue_id=c), audio=f"{c}.wav") for c in "abc"], artifacts={"story-1.wav": "x"}, rejected_proposals=[{}], stories=[
    dict(audio="story-1.wav", proposal=dict(audience_takeaway="t", beats=[
        dict(cue_id="a", meaning="m", context_cue_ids=["a"]),
        dict(cue_id="b", meaning="m", context_cue_ids=["a", "b"]),
        dict(cue_id="c", meaning="m", context_cue_ids=["b"])]))])


@pytest.fixture
def song_story(tmp_path, monkeypatch):
    import clipflow.application.dialogue_story_reviews as reviews

    directory = tmp_path / "song" / "stories"
    directory.mkdir(parents=True)
    (directory / "stories.json").write_text(json.dumps(SONG_STORY), encoding="utf-8")
    (directory / "state.json").write_text(json.dumps(dict(identity=dict(input_path="m.json"))), encoding="utf-8")
    monkeypatch.setattr(reviews, "load_story_review",
                        lambda path: (json.loads(Path(path).read_text(encoding="utf-8")), tmp_path / "m" / "m.json"))
    monkeypatch.setattr("clipflow.dialogue.reviews.export_story_audio",
                        lambda sources, destination: destination.write_bytes(
                            "|".join(Path(s).relative_to(tmp_path).as_posix() for s in sources).encode()))
    return directory / "stories.json"


def test_a_chapter_story_tells_only_its_lines_and_drops_links_to_earlier_chapters(tmp_path, song_story):
    from clipflow.application.editing.song_voice import chapter_story

    path = chapter_story(song_story, ["b", "c"], tmp_path / "chapter-1")
    data = json.loads(path.read_text(encoding="utf-8"))
    beats = data["stories"][0]["proposal"]["beats"]
    # Line a was heard in an earlier chapter: b keeps only itself as context, c keeps b.
    assert [(b["cue_id"], b["context_cue_ids"]) for b in beats] == [("b", ["b"]), ("c", ["b"])]
    # Music fit hears the chapter's own lines, cut from the song story's moment auditions.
    audio = path.parent / data["stories"][0]["audio"]
    assert audio.read_bytes() == b"m/b.wav|m/c.wav"
    assert data["stories"][0]["audio_status"] == "exported_original_mix"
    assert list(data["artifacts"]) == [audio.name]
    assert path.name == "stories.json"
    state = json.loads((path.parent / "state.json").read_text(encoding="utf-8"))
    assert state["stages"]["stories"]["status"] == "complete"
    # A resumed chapter reuses its story; a changed song story is refused.
    assert chapter_story(song_story, ["b", "c"], tmp_path / "chapter-1") == path
    song_story.write_text(json.dumps(dict(SONG_STORY, source_id="other")), encoding="utf-8")
    with pytest.raises(ValueError, match="story changed"):
        chapter_story(song_story, ["b", "c"], tmp_path / "chapter-1")


def test_a_chapter_story_tells_the_later_story_the_song_took(tmp_path, song_story):
    from clipflow.application.editing.song_voice import chapter_story

    later = dict(audio="story-2.wav", proposal=dict(audience_takeaway="t2", beats=[
        dict(cue_id="d", meaning="m", context_cue_ids=["d"])]))
    data = dict(SONG_STORY, moments=SONG_STORY["moments"] + [dict(option=dict(cue_id="d"), audio="d.wav")],
                stories=SONG_STORY["stories"] + [later])
    song_story.write_text(json.dumps(data), encoding="utf-8")
    path = chapter_story(song_story, ["d"], tmp_path / "chapter-1")
    story = json.loads(path.read_text(encoding="utf-8"))["stories"][0]
    assert story["proposal"]["audience_takeaway"] == "t2"
    assert [b["cue_id"] for b in story["proposal"]["beats"]] == ["d"]


def test_chapter_lines_must_come_from_the_song_story(tmp_path, song_story):
    from clipflow.application.editing.song_voice import chapter_story

    with pytest.raises(ValueError, match="song's story"):
        chapter_story(song_story, ["b", "z"], tmp_path / "chapter-1")


def voiced_song(song, monkeypatch, fail_voice=False, lines=None, refuse=0, planned_lines=None):
    """Run a song whose chapter 1 holds one line; returns the generate_edit calls with their voice options."""
    from clipflow.application import generate
    from clipflow.application.editing import map_outline, song_voice
    from tests.integration.editing.test_song_edit import outline

    monkeypatch.setattr(song_voice, "song_voice_story", lambda *a, **k: dict(
        status="ready", lines=lines or [dict(cue_id="a")], stories="song/stories.json", path="voice.json",
        transcript="voice/transcript.json"))
    monkeypatch.setattr(song_voice, "chapter_story", lambda stories, cues, directory: (stories, cues))

    def planned(block_map, audio, db, brief, provider, output_dir, episode_map_path=None, voice_lines=None):
        if planned_lines is not None:
            planned_lines.append([l["cue_id"] for l in voice_lines or []])
        if voice_lines and planned_lines is not None and len(planned_lines) <= refuse:
            path = Path(output_dir) / "map_outline.json"
            path.write_text(json.dumps(dict(status="insufficient_context", chapters=[])), encoding="utf-8")
            return dict(output=str(path))
        result = outline(Path(output_dir))
        path = Path(result["output"])
        data = json.loads(path.read_text(encoding="utf-8"))
        data["chapters"][1]["voice_lines"] = voice_lines
        path.write_text(json.dumps(data), encoding="utf-8")
        return result

    monkeypatch.setattr(map_outline, "outline_map", planned)
    calls, transcripts, original = [], {}, generate.generate_edit

    def generate_edit(video, audio, output, **kw):
        transcripts[Path(output).name] = kw.pop("transcript_path", None)
        # Every chapter, voiced or not, knows the faces other chapters saw talking.
        assert callable(kw["known_talking"])
        calls.append((Path(output).name, kw.get("dialogue"), kw.get("voice_story")))
        if fail_voice and kw.get("dialogue"):
            raise ValueError("Choose a non-rejected voice intent with a preferred music region")
        return original(video, audio, output, **kw)

    monkeypatch.setattr(generate, "generate_edit", generate_edit)
    result = run(song, dialogue=True)
    # Voiced chapters read the song's transcript instead of transcribing the source again.
    assert {k: v for k, v in transcripts.items() if v} == {
        k: "voice/transcript.json" for k, _, voiced in calls if voiced}
    return result, sorted(calls)


def test_a_chapter_with_lines_is_cut_with_its_part_of_the_song_story(song, monkeypatch):
    result, calls = voiced_song(song, monkeypatch)
    assert calls == [("chapter-0.mp4", None, None),
                     ("chapter-1.mp4", True, ("song/stories.json", ["a"])),
                     ("chapter-2.mp4", None, None)]
    assert len(result["chapters"]) == 3


def test_a_voiced_chapter_that_fails_is_cut_to_its_music(song, monkeypatch):
    result, calls = voiced_song(song, monkeypatch, fail_voice=True)
    assert ("chapter-1.music.mp4", None, None) in calls and ("chapter-1.mp4", True, ("song/stories.json", ["a"])) in calls
    # The chapter keeps its own footage instead of falling back to block footage.
    assert not song.fallbacks


def test_the_catalog_stamp_can_cover_one_chapter_only(indexed):  # noqa: F811
    from clipflow.application.editing.dialogue_timing import _catalog_stamp
    from clipflow.catalog import fingerprint_source

    source, database = indexed
    snapshot, whole = _catalog_stamp(database, fingerprint_source(source))
    first = snapshot["shots"][0]["shot_id"]
    _, one = _catalog_stamp(database, fingerprint_source(source), {first})
    assert one != whole and _catalog_stamp(database, fingerprint_source(source), {first})[1] == one



def test_the_song_remembers_talking_faces_from_every_chapter(tmp_path):
    from clipflow.application.editing.song import song_talking_shots

    def report(path, mouths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(parts=[dict(candidates=[
            dict(shot_id=s, verdict="confirmed", talking_mouth=m) for s, m in mouths.items()])])), encoding="utf-8")

    report(tmp_path / "chapter-0.catalog-job" / "joint" / "verified-0.json", {"a": "yes", "b": "no"})
    report(tmp_path / "chapter-1.music.catalog-job" / "verified-1.json", {"c": "yes", "d": "unclear"})
    # A report being replaced, or one with another shape, is skipped until the next call.
    (tmp_path / "chapter-2.catalog-job").mkdir()
    (tmp_path / "chapter-2.catalog-job" / "verified-capacity-0.json").write_text("{}", encoding="utf-8")
    assert song_talking_shots(tmp_path) == {"a", "c"}


def line(cue, seconds):
    return dict(cue_id=cue, source_start=0.0, source_end=seconds)


def test_a_refused_voice_outline_drops_its_longest_line_and_plans_again(song, monkeypatch):
    # Live 4d64: the outline refused a 31.4 s line and the whole song failed at 10%.
    seen = []
    result, calls = voiced_song(song, monkeypatch, lines=[line("a", 9.0), line("long", 31.4)],
                                refuse=1, planned_lines=seen)
    assert seen == [["a", "long"], ["a"]]
    assert ("chapter-1.mp4", True, ("song/stories.json", ["a"])) in calls
    assert (song.root / "run" / "map_outline.1.insufficient_context.json").is_file()


def test_when_every_voice_outline_is_refused_the_song_is_cut_to_music(song, monkeypatch):
    seen = []
    result, calls = voiced_song(song, monkeypatch, lines=[line("a", 9.0), line("b", 5.0)],
                                refuse=2, planned_lines=seen)
    assert seen == [["a", "b"], ["b"], []]
    assert calls and not any(voiced for _, voiced, _ in calls)



def test_a_voiced_chapter_that_falls_back_to_blocks_keeps_its_lines(song, monkeypatch):
    from clipflow.application.editing import song as song_module

    # Live cf04: block footage played music only, so two chapters lost their lines.
    kept = []
    monkeypatch.setattr(song_module, "fallback_with_voice",
                        lambda plan, lines, voice, directory, music: kept.append(
                            ([l["cue_id"] for l in lines], directory.name)) or plan)
    song.statuses[1] = "insufficient_capacity"
    result, _ = voiced_song(song, monkeypatch, fail_voice=True)
    assert song.fallbacks and kept == [(["a"], "chapter-1.fallback-voice")]
    assert result["chapters"][1]["status"] == "draft_needs_review"


def test_a_voiced_chapter_cut_to_music_is_told_its_voice_is_gone(song, monkeypatch):
    # Live 6616: the music-only ending kept "give the closing cue space" and held an empty 8 s shot.
    voiced_song(song, monkeypatch, fail_voice=True)
    themes = {name: theme for _, _, theme, name in (c for c in song.calls if isinstance(c, tuple))}
    assert themes["chapter-1.block_selection.json"].endswith(
        "\nThe planned voice lines could not be used: cut this chapter to the music alone.")
    assert "voice lines" not in themes["chapter-0.block_selection.json"]
