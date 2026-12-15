import json

import pytest

from clipflow.application.editing import agent_cut

pytestmark = pytest.mark.core


def shot(sid, start, end):
    return dict(shot_id=sid, candidate=dict(source_start=start, source_end=end, file_path="v.mp4"))


def test_shots_in_range_keeps_overlap_in_source_order():
    snapshot = dict(shots=[shot("b", 10, 12), shot("a", 0, 5), shot("c", 20, 30)])
    found = agent_cut.shots_in_range(snapshot, 4, 11)
    assert [s["shot_id"] for s in found] == ["a", "b"]
    assert agent_cut.overview_shots(found) == (found, False)


def test_overview_shots_thins_evenly():
    snapshot = dict(shots=[shot(str(i), i, i + 1) for i in range(100)])
    all_shots = agent_cut.shots_in_range(snapshot, 0, 100)
    assert len(all_shots) == 100
    found, thinned = agent_cut.overview_shots(all_shots, limit=10)
    assert thinned
    assert [s["shot_id"] for s in found] == [str(i) for i in range(0, 100, 10)]


def clip(start, end):
    return dict(source_start=start, source_end=end)


def test_a_talking_clip_with_no_voice_is_a_problem_and_back_jumps_are_only_notes():
    clips = [clip(10, 12), clip(2, 4), clip(5, 6)]
    problems, offers = agent_cut.cut_findings(clips, [(2.0, 4.0)])
    assert problems == ["clip 1 talks in the source (100%) and is silent here: pick another shot; "
                        "verify visible speech in motion with check_cut"] and offers == []
    assert agent_cut.order_notes(clips) == [
        "clip 1 goes back 8.0 s in the source; make sure it does not contradict what the viewer already saw"]
    assert agent_cut.order_notes([clip(0, 2), clip(3, 5)]) == []


def test_a_quiet_forward_cut_has_no_problems():
    assert agent_cut.cut_problems([clip(0, 2), clip(3, 5)], [(10.0, 11.0)]) == []
    assert agent_cut.cut_problems([clip(0, 2)], None) == []


def test_try_cut_reports_an_untimable_cut_instead_of_raising(monkeypatch, tmp_path):
    def short(*args, **kwargs):
        raise ValueError("Shots cover 4.0 of 20 s; add shots or shorten")

    monkeypatch.setattr("clipflow.application.steps.free_edit", short)
    chapter = dict(brief="Rival", story="the ambush", needs=["a", "b", "c"], source=[0, 60])
    result = agent_cut.try_cut("v.mp4", ["abcdefgh"], "a.mp3", tmp_path / "cut.mp4", music_start=0, duration=20,
                               catalog=tmp_path / "c.sqlite3", chapter=chapter, needs=[0])
    assert result == dict(status="problems", brief="Rival", story="the ambush",
                          problems=["Shots cover 4.0 of 20 s; add shots or shorten"], notes=[],
                          plan=None, clips=[], voices=[], sheets=[])


def test_try_cut_needs_a_planned_chapter_and_a_need_per_shot(tmp_path):
    def cut(chapter, needs):
        return agent_cut.try_cut("v.mp4", ["abcdefgh", "ijklmnop"], "a.mp3", tmp_path / "cut.mp4", music_start=42.1,
                                 duration=20, catalog=tmp_path / "c.sqlite3", chapter=chapter, needs=needs)

    assert cut(None, [0, 1])["problems"] == [
        "no plan_song chapter covers 42.10 s for 20.00 s; call look_song, then plan_song "
        "(one chapter is enough for a short edit)"]
    chapter = dict(brief="Rival", story="the ambush", needs=["a", "b", "c"], source=[0, 60])
    message = "give needs: one index of this chapter's 3 needs per shot (0-2), e.g. needs=[0, 0, 1, 2] for four shots"
    for needs in ([0], [0, 3], [0, -1], [0, "1"]):
        assert cut(chapter, needs)["problems"] == [message]
    assert cut(dict(chapter, plan_status="problems"), [0, 1])["problems"] == [
        "the plan still has problems; fix them with plan_song until its status is ok, then cut"]


@pytest.mark.parametrize("options, expected", [
    ({}, False), ({"own_lines": False}, False), ({"own_lines": True}, True),
    ({"auto_shift": True}, False),
    ({"speeds": [0.5]}, False),
    ({"retiming": [{"clip": 0, "speed": 0.75}]}, False),
    ({"ramps": [{"clip": 0, "entry": 1.5, "exit": 0.5}]}, False),
    ({"events": [{"clip": 0, "source_event": 12, "target_beat": 6.5}]}, False),
])
def test_mcp_tools_return_json_and_sheets(options, expected):
    import pytest

    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    calls = []

    class Jobs:
        def look_source(self, *args, include_frames=True):
            assert include_frames is True
            calls.append(("look_source", args))
            return dict(shots=[dict(scene=0)], sheets=[b"\xff\xd8look"])

        def try_cut(self, *args, own_lines, auto_shift, events, speeds=None, ramps=None, retiming=None):
            assert retiming == options.get("retiming")
            assert ramps == options.get("ramps")
            assert auto_shift is options.get("auto_shift", False)
            assert speeds == options.get("speeds")
            assert events == options.get("events")
            assert own_lines is expected
            calls.append(("try_cut", args))
            return dict(status="ok", problems=[], sheets=[b"\xff\xd8cut", b"\xff\xd8two"])

    async def check():
        server = create_server(Jobs())
        look = await server.call_tool("look_source", {"video": "v.mp4", "start": 5, "end": 9})
        cut = await server.call_tool("try_cut", {"video": "v.mp4", "shots": ["abcdefgh"], "audio": "a.mp3",
                                                 "needs": [0], "music_start": 3,
                                                 "duration": 20, **options})
        return list(look[0] if isinstance(look, tuple) else look), list(cut[0] if isinstance(cut, tuple) else cut)

    look, cut = anyio.run(check)
    assert calls == [("look_source", ("v.mp4", 5, 9, None, None)),
                     ("try_cut", ("v.mp4", ["abcdefgh"], [0], "a.mp3", 3, 20, None, None, None, None, None))]
    assert [p.type for p in look] == ["text", "text", "image"]
    assert '"scene": 0' in look[0].text and "sheets" not in look[0].text
    assert [p.type for p in cut] == ["text", "text", "image", "text", "image"]


@pytest.mark.parametrize("page", [None, 1])
def test_look_source_optional_frames_through_mcp(tmp_path, monkeypatch, page):
    """Keep paged and thinned metadata identical without building image sheets."""
    pytest.importorskip("mcp")
    import anyio

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog
    from clipflow.contracts.media import CandidateSegment
    from clipflow.interfaces.mcp.tools import create_server

    video = tmp_path / "source.mp4"
    video.write_bytes(b"fixture")
    candidates = [CandidateSegment(asset_id="source", file_path=str(video), source_start=i, source_end=i + 1)
                  for i in range(60)]
    with SourceCatalog(tmp_path / ".clipflow-library/catalog.sqlite3") as catalog:
        catalog.import_source(video, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
    monkeypatch.setattr(agent_cut, "muted_spans", lambda video: [(0, 2)])
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: [(2, 5)])
    calls = []

    def sheets(spans):
        calls.append(len(spans))
        return [b"fixture"]

    monkeypatch.setattr(agent_cut, "frame_sheets", sheets)
    monkeypatch.setattr(agent_cut, "cut_sheets", sheets)
    jobs = EditJobs(Workspace(tmp_path))

    async def compare():
        server = create_server(jobs)

        async def read(**extra):
            result = await server.call_tool("look_source", dict(video=video.name, page=page, **extra))
            blocks = result[0] if isinstance(result, tuple) else result
            return json.loads(blocks[0].text), [b.type for b in blocks]

        default, types = await read()
        assert types == ["text", "text", "image"]
        assert default["frames"] == ("middle" if page is None else "start, middle, end")
        assert await read(include_frames=True) == (default, types)
        calls.clear()
        assert await read(include_frames=False) == (dict(default, frames=None), ["text"])
        assert calls == []
        assert not (tmp_path / "output/mcp/looks").exists()

    try:
        anyio.run(compare)
    finally:
        jobs.close()


def test_source_speech_uses_word_times_not_stretched_segments(monkeypatch):
    from clipflow.contracts.speech import SpeechAnalysis

    def word(w, s, e):
        return dict(word=w, start=s, end=e, probability=0.9)
    # 48de: one line's segment spanned 34 s of fight with words only at its ends.
    analysis = SpeechAnalysis.model_validate(dict(file_path="s.mp4", duration=100, segments=[
        dict(text="a b", start=10.0, end=44.0, words=[word("a", 10.0, 10.5), word("b", 43.5, 44.0)]),
        dict(text="c", start=50.0, end=51.0, words=[word("c", 50.0, 51.0)])]))
    monkeypatch.setattr("clipflow.dialogue.store.latest_transcript_id", lambda c, s: "t")
    monkeypatch.setattr("clipflow.dialogue.store.get_transcript", lambda c, t: analysis)

    class Database:
        connection = None

    speech = agent_cut.source_speech(Database(), "source")
    assert agent_cut.cut_problems([clip(20, 30)], speech) == []
    assert agent_cut.cut_findings([clip(50, 51.2)], speech)[0][0].startswith("clip 0 talks in the source (83%)")


def timed(t0, t1, s0, s1):
    return dict(timeline_start=t0, timeline_end=t1, source_start=s0, source_end=s1)


def voice(line, at, s0, s1):
    return dict(line=line, at=at, duration=s1 - s0, source_start=s0, source_end=s1)


@pytest.mark.parametrize("speed", [0.5, 2.0])
def test_own_dialogue_requires_normal_speed(speed):
    clip = dict(timed(0, 2 / speed, 10, 12), speed=speed)
    line = voice(0, 0, 10, 11)

    problems = agent_cut.cut_problems(
        [clip], [(10, 11)], [line]
    )

    assert any("use 1.0x to preserve lip sync" in p
               for p in problems)


def test_normal_speed_preserves_own_dialogue():
    clip = dict(timed(0, 2, 10, 12), speed=1.0)
    line = voice(0, 0, 10, 12)

    assert agent_cut.cut_problems(
        [clip], [(10, 12)], [line]
    ) == []


def test_slow_motion_allows_voiceover():
    clip = dict(timed(0, 4, 10, 12), speed=0.5)
    line = voice(0, 0, 50, 52)

    assert agent_cut.cut_problems(
        [clip], [], [line]
    ) == []


def test_slow_motion_allows_silent_action():
    clip = dict(timed(0, 4, 10, 12), speed=0.5)

    assert agent_cut.cut_problems([clip], []) == []


def test_voice_outside_clip_does_not_lock_speed():
    clip = dict(timed(0, 4, 10, 12), speed=0.5)
    line = voice(0, 4, 10, 12)

    assert not agent_cut.requires_normal_speed(clip, line)


def test_sync_clip_moves_inside_its_shot_and_reports_the_miss():
    clip = timed(0, 2, 100.0, 102.0)
    moved, miss = agent_cut.sync_clip(clip, dict(source_start=101.0), (99.0, 110.0))
    assert (moved["source_start"], moved["source_end"], miss) == (101.0, 103.0, 0.0)
    # Near the shot's end the clip keeps its length and misses the line's start.
    moved, miss = agent_cut.sync_clip(clip, dict(source_start=108.0), (99.0, 109.0))
    assert round(moved["source_end"], 3) == round(109.0 - 1 / 30, 3) and round(miss, 2) == 1.03


def test_voice_problems_name_overrun_overlap_and_other_mouths():
    clips = [timed(0, 2, 10, 12), timed(2, 4, 50, 52)]
    speech = [(50.0, 52.0)]
    problems = agent_cut.cut_problems(clips, speech, [voice(0, 0.0, 30, 32.5), voice(1, 2.0, 40, 43)])
    assert problems[0].startswith("line 1 ends 1.0 s after the edit")
    assert problems[1].startswith("line 1 starts 0.5 s before line 0 ends")
    assert problems[2].startswith("clip 1 shows another mouth talking (100%) under line 0")


def test_a_clip_synced_to_its_line_is_quiet_but_off_sync_is_named():
    speech = [(50.0, 52.0)]
    synced = agent_cut.cut_problems([timed(2, 4, 50, 52)], speech, [voice(0, 2.0, 50, 52)])
    assert synced == []
    off = agent_cut.cut_problems([timed(2, 4, 50, 52)], speech, [voice(0, 3.0, 50, 51)])
    assert off[0].startswith("clip 0 is line 0's own shot but its mouth is off the voice")


def test_place_lines_starts_on_the_clip_and_syncs_its_own_shot():
    clips = [timed(0, 2, 10, 12), timed(2, 4, 50, 52)]
    line = dict(line=0, at_clip=1, text="hi", source_start=51.0, source_end=52.0, duration=1.0)
    placed, voices, problems = agent_cut.place_lines(clips, [line], [(9, 13), (49, 60)])
    assert placed[1]["source_start"] == 51.0 and voices[0]["at"] == 2 and problems == []
    late = dict(line, source_start=58.5, source_end=59.5)
    placed, voices, problems = agent_cut.place_lines(clips, [late], [(9, 13), (49, 59.6)])
    assert problems == [] and agent_cut.in_sync(placed[1], voices[0])
    assert placed[1]["source_start"] < 58.5 and voices[0]["at"] == pytest.approx(2 + 58.5 - placed[1]["source_start"])
    early = dict(line, source_start=48.76, source_end=50.5)
    placed, voices, problems = agent_cut.place_lines(clips, [early], [(9, 13), (49, 60)])
    assert placed[1]["source_start"] == 49 and voices[0]["at"] == pytest.approx(1.76)
    assert agent_cut.in_sync(placed[1], voices[0])
    _, _, problems = agent_cut.place_lines(clips, [dict(line, at_clip=5)], [None, None])
    assert problems == ["line 0: at_clip 5 is not in this cut of 2 clips"]


def test_line_spans_resolve_segments_and_reject_bad_lines():
    import pytest

    from clipflow.contracts.speech import SpeechAnalysis

    def word(w, s, e):
        return dict(word=w, start=s, end=e, probability=0.9)

    analysis = SpeechAnalysis.model_validate(dict(file_path="s.mp4", duration=100, segments=[
        dict(text="a", start=10.0, end=11.0, words=[word("a", 10.0, 11.0)]),
        dict(text="b", start=12.0, end=13.0, words=[word("b", 12.0, 13.0)])]))
    spans = agent_cut.line_spans(analysis, [dict(segments=[0, 1], at_clip=2)])
    assert spans[0]["text"] == "a b" and spans[0]["at_clip"] == 2
    assert spans[0]["source_start"] <= 10.0 and spans[0]["source_end"] >= 13.0
    with pytest.raises(ValueError, match="not in the transcript"):
        agent_cut.line_spans(analysis, [dict(segments=[1, 5], at_clip=0)])
    with pytest.raises(ValueError, match="whole numbers"):
        agent_cut.line_spans(analysis, [dict(segments="0", at_clip=0)])


def reviewed(plan, problems=()):
    from clipflow.application.editing import speech_review

    clips = json.loads(plan.read_bytes())["clips"]
    data = dict(problems=list(problems), speech_revision=speech_review.revision(plan, clips),
                seen=[dict(clip=i, speech="none") for i in range(len(clips))])
    agent_cut.cut_artifact(plan, ".seen.json").write_text(json.dumps(data))


def apply_fixture(monkeypatch, tmp_path, effects):
    import contextlib
    import json

    plan = tmp_path / "cut.edit_plan.json"
    plan.write_text(json.dumps(dict(music_path="song.mp3", music_start=40.0, music_end=44.0, clips=[
        dict(asset_path="v.mp4", source_start=10.0, source_end=14.0, timeline_start=40.0, timeline_end=44.0)])))
    (tmp_path / "cut.voices.json").write_text(json.dumps(dict(voices=[dict(
        line=0, at_clip=0, text="hi", source_start=10.5, source_end=11.5, duration=1.0, at=40.5)])))
    (tmp_path / "cut.check.json").write_text(json.dumps(dict(status="problems", problems=["clip 0 goes back"])))
    rendered = []

    def isolate(options, directory, joint_sha256):
        return dict(stems={o.cue_id: dict(asset_path="stem.wav", source_start=0.0, source_end=1.0) for o in options})

    def render(edit, output):
        rendered.append(edit)
        return output

    monkeypatch.setattr("clipflow.application.editing.dialogue_generation.isolate_verified_dialogue_stems", isolate)
    monkeypatch.setattr("clipflow.rendering.render_preview", render)
    monkeypatch.setattr("clipflow.rendering.voice_levels.fit_voice_mix", lambda edit, duck_db=None: None)
    monkeypatch.setattr("clipflow.catalog.fingerprint_source", lambda path: "f" * 64)
    monkeypatch.setattr("clipflow.catalog.SourceCatalog", lambda path: contextlib.nullcontext(None))
    monkeypatch.setattr(agent_cut, "load_transcript", lambda database, source_id: None)
    monkeypatch.setattr("clipflow.bootstrap.create_effects_separator", lambda: None)
    monkeypatch.setattr("clipflow.application.editing.effects.add_source_effects", effects)
    reviewed(plan)
    return plan, rendered


def test_apply_cut_places_voices_and_keeps_open_problems(monkeypatch, tmp_path):
    plan, rendered = apply_fixture(monkeypatch, tmp_path, lambda *args: tmp_path / "bed.wav")
    result = agent_cut.apply_cut(plan, catalog=tmp_path / "c.sqlite3")
    overlay = rendered[0].dialogue_overlays[0]
    assert (overlay.timeline_start, overlay.asset_path) == (40.5, "stem.wav")
    assert result["source_effects"] is True and result["voices"] == ["hi"]
    assert result["scene_audio"] == {
        "status": "included", "path": str(tmp_path / "bed.wav"), "warning": None,
    }
    assert result["open_problems"] == ["clip 0 goes back"]
    assert result["preview"].endswith("cut.final.mp4")


def test_dotted_cut_uses_its_own_dialogue_and_review(monkeypatch, tmp_path):
    plan, rendered = apply_fixture(monkeypatch, tmp_path, lambda *args: tmp_path / "bed.wav")
    dotted = plan.rename(tmp_path / "cut.v2.edit_plan.json")
    (tmp_path / "cut.voices.json").rename(tmp_path / "cut.v2.voices.json")
    (tmp_path / "cut.v2.check.json").write_text(json.dumps(dict(problems=["v2 only"])))
    reviewed(dotted, ["review v2"])
    result = agent_cut.apply_cut(dotted, catalog=tmp_path / "c.sqlite3")
    assert result["voices"] == ["hi"] and rendered[0].dialogue_overlays
    assert result["open_problems"] == ["v2 only", "review v2"]
    assert result["preview"].endswith("cut.v2.final.mp4")


def test_apply_cut_keeps_the_video_when_effects_fail(monkeypatch, tmp_path):
    def broken(*args):
        raise RuntimeError("separator failed")

    plan, _ = apply_fixture(monkeypatch, tmp_path, broken)
    result = agent_cut.apply_cut(plan, catalog=tmp_path / "c.sqlite3")
    assert result["source_effects"] is False and result["preview"].endswith("cut.final.mp4")
    assert result["scene_audio"]["status"] == "failed"
    assert result["scene_audio"]["path"] is None
    assert result["scene_audio"]["warning"]


@pytest.mark.parametrize("enabled, status", [(True, "empty"), (False, "disabled")])
def test_apply_cut_distinguishes_empty_and_disabled_scene_audio(monkeypatch, tmp_path, enabled, status):
    def empty(*args):
        assert enabled
        return None

    plan, _ = apply_fixture(monkeypatch, tmp_path, empty)
    result = agent_cut.apply_cut(plan, catalog=tmp_path / "c.sqlite3", source_effects=enabled)
    assert result["source_effects"] is False
    assert result["scene_audio"] == {"status": status, "path": None, "warning": None}


def test_mcp_apply_cut_forwards_to_jobs():
    import pytest

    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    class Jobs:
        def apply_cut(self, *args):
            return dict(args=list(args))

    async def check():
        return await create_server(Jobs()).call_tool("apply_cut", {"plan": "output/mcp/cut-1/cut.edit_plan.json"})

    result = anyio.run(check)
    text = (result[0] if isinstance(result, tuple) else result)[0].text
    assert '"output/mcp/cut-1/cut.edit_plan.json"' in text and "true" in text


def _render_fixture(output_dir):
    preview, final = output_dir / "cut.final.mp4", output_dir / "cut.final.edit_plan.json"
    preview.write_bytes(b"preview")
    final.write_text("{}")
    return dict(preview=str(preview), plan=str(final), open_problems=[])


def _wait_for_cut(jobs, plan, **options):
    import time

    for _ in range(200):
        state = jobs.apply_cut(str(plan), **options)
        if state["state"] != "rendering":
            return state
        time.sleep(0.02)
    pytest.fail("apply_cut did not publish its result")


@pytest.mark.parametrize("change", ["changed", "missing", "legacy"])
def test_cut_scene_audio_reuse(monkeypatch, tmp_path, change):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    plan = tmp_path / "cut.edit_plan.json"
    plan.write_text("{}")
    (tmp_path / "cut.seen.json").write_text('{"problems":[]}')
    bed = tmp_path / "scene.wav"
    bed.write_bytes(b"original")

    def render(path, **kw):
        return dict(_render_fixture(kw["output_dir"]), source_effects=True,
                    scene_audio=dict(status="included", path=str(bed), warning=None))

    monkeypatch.setattr(agent_cut, "apply_cut", render)
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    original = _wait_for_cut(jobs, plan)
    assert original["scene_audio"]["status"] == "included"
    assert jobs.apply_cut(str(plan)) == original
    if change == "changed":
        bed.write_bytes(b"modified")
    elif change == "missing":
        bed.rename(tmp_path / "moved.wav")
    else:
        receipt = jobs._cut_result_file([plan.resolve()])
        data = json.loads(receipt.read_bytes())
        del data["scene_digest"]
        del data["result"]["scene_audio"]
        receipt.write_text(json.dumps(data))
    restored = EditJobs(Workspace(tmp_path), operations=object()).apply_cut(str(plan))
    assert restored["state"] == "done"
    assert restored["preview"] == original["preview"]
    assert restored["scene_audio"]["status"] == "unverified"
    assert restored["scene_audio"]["path"] is None
    assert restored["scene_audio"]["warning"]


@pytest.mark.parametrize("restart", [False, True])
def test_cut_reuse_checks_inputs_options_and_outputs(monkeypatch, tmp_path, restart):
    from pathlib import Path

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    plan = tmp_path / "cut.edit_plan.json"
    plan.write_text("{}")
    seen = tmp_path / "cut.seen.json"
    seen.write_text('{"problems":[]}')
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    monkeypatch.setattr(agent_cut, "apply_cut", lambda path, **kw: _render_fixture(kw["output_dir"]))
    first = _wait_for_cut(jobs, plan)
    assert first["state"] == "done"
    if restart:
        jobs = EditJobs(Workspace(tmp_path), operations=object())
    assert _wait_for_cut(jobs, plan, duck_db=-4) == first
    previous = first
    for opts in (dict(duck_db=-8), dict(duck_db=-8, source_effects=False)):
        current = _wait_for_cut(jobs, plan, **opts)
        assert current["state"] == "done" and current["preview"] != previous["preview"]
        previous = current
    assert Path(first["preview"]).is_file()
    media = tmp_path / "music.wav"
    media.write_bytes(b"original")
    plan.write_text('{"music_path":"music.wav"}')
    with pytest.raises(ValueError, match="apply_cut has not finished"):
        jobs.look_final(plan.name)
    revised = _wait_for_cut(jobs, plan, **opts)
    assert revised["preview"] != previous["preview"]
    media.write_bytes(b"replaced")
    remixed = _wait_for_cut(jobs, plan, **opts)
    assert remixed["preview"] != revised["preview"]
    Path(remixed["preview"]).unlink()
    assert _wait_for_cut(jobs, plan, **opts)["preview"] != remixed["preview"]
    seen.write_text('{"problems":["recheck"]}')
    assert jobs.apply_cut(plan.name, **opts)["state"] == "open"


def test_render_receipt_error_ends_polling(monkeypatch, tmp_path):
    from clipflow.application.mcp import jobs
    from clipflow.application.mcp.workspace import Workspace

    plan = tmp_path / "cut.edit_plan.json"
    plan.write_text("{}")
    (tmp_path / "cut.seen.json").write_text('{"problems":[]}')

    def broken(*args, **kwargs):
        raise OSError("receipt unavailable")

    monkeypatch.setattr(agent_cut, "apply_cut", lambda path, **kw: _render_fixture(kw["output_dir"]))
    monkeypatch.setattr(jobs, "write_json_atomic", broken)
    state = _wait_for_cut(jobs.EditJobs(Workspace(tmp_path), operations=object()), plan)
    assert state["state"] == "failed" and "receipt unavailable" in state["error"]


@pytest.mark.parametrize("change", ["none", "plan", "preview", "missing_identity"])
def test_changed_render_cannot_be_reviewed_or_sent_to_ae(monkeypatch, tmp_path, change):
    from pathlib import Path

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    plan = tmp_path / "cut.edit_plan.json"
    plan.write_text("{}")
    (tmp_path / "cut.seen.json").write_text('{"problems":[]}')
    monkeypatch.setattr(agent_cut, "apply_cut", lambda path, **kw: _render_fixture(kw["output_dir"]))
    monkeypatch.setattr(agent_cut, "look_final", lambda *args: dict(status="look"))
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    first = _wait_for_cut(jobs, plan)
    assert first["state"] == "done"
    if change == "missing_identity":
        receipt = jobs._cut_result_file([plan])
        record = json.loads(receipt.read_text(encoding="utf8"))
        record.pop("output_identity", None)
        receipt.write_text(json.dumps(record), encoding="utf8")
    elif change != "none":
        Path(first[change]).write_bytes(b"changed")
    jobs.close()
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    if change == "none":
        assert _wait_for_cut(jobs, plan) == first
        return
    with pytest.raises(ValueError, match="has not finished"):
        jobs.look_final(**first["look_final_args"])
    second = _wait_for_cut(jobs, plan)
    assert second["state"] == "done" and second["plan"] != first["plan"]
    assert Path(first["plan"]).is_file() and Path(first["preview"]).is_file()


def test_jobs_apply_cut_renders_in_background_and_reports_state(monkeypatch, tmp_path):
    import threading

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    run = tmp_path / "output" / "mcp" / "cut-1"
    run.mkdir(parents=True)
    plan = run / "cut.edit_plan.json"
    plan.write_text("{}")
    (run / "cut.seen.json").write_text('{"problems": []}')
    release = threading.Event()

    def slow(path, catalog, source_effects, output_dir, duck_db=None):
        release.wait(5)
        return _render_fixture(output_dir)

    monkeypatch.setattr(agent_cut, "apply_cut", slow)
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    assert jobs.apply_cut(str(plan))["state"] == "rendering"
    assert jobs.apply_cut(str(plan))["state"] == "rendering"
    with pytest.raises(ValueError, match="Another version"):
        jobs.apply_cut(str(plan), duck_db=-8)
    release.set()
    for _ in range(100):
        state = jobs.apply_cut(str(plan))
        if state["state"] != "rendering":
            break
        threading.Event().wait(0.05)
    assert state["state"] == "done" and state["preview"].endswith("cut.final.mp4")
    assert state["plan"].endswith("cut.final.edit_plan.json")
    restarted = EditJobs(Workspace(tmp_path), operations=object())
    monkeypatch.setattr(agent_cut, "apply_cut", lambda *a, **k: pytest.fail("rendered twice"))
    assert restarted.apply_cut(str(plan)) == state


def test_jobs_apply_cut_reports_a_failed_render(monkeypatch, tmp_path):
    import threading

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    run = tmp_path / "output" / "mcp" / "cut-2"
    run.mkdir(parents=True)
    plan = run / "cut.edit_plan.json"
    plan.write_text("{}")
    (run / "cut.seen.json").write_text('{"problems": []}')

    def broken(path, catalog, source_effects, output_dir, duck_db=None):
        raise ValueError("no stem")

    monkeypatch.setattr(agent_cut, "apply_cut", broken)
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    jobs.apply_cut(str(plan))
    for _ in range(100):
        state = jobs.apply_cut(str(plan))
        if state["state"] != "rendering":
            break
        threading.Event().wait(0.05)
    assert state == dict(state="failed", error="ValueError: no stem", plans=[str(plan.resolve())])


def test_seam_problems_name_repeated_footage_and_a_back_jump_is_a_note():
    earlier = [[clip(100, 102), clip(105, 107)], [clip(200, 202), clip(210, 212)]]
    cut = [clip(106, 108), clip(220, 221)]
    assert agent_cut.seam_problems(cut, earlier) == [
        "clip 0 repeats footage of chapter 0 (source 106.0-108.0); pick another shot"]
    assert agent_cut.seam_notes(cut, earlier) == [
        "clip 0 goes back 104.0 s from the end of the previous chapter; make sure it does not contradict what "
        "the viewer already saw"]
    assert agent_cut.seam_problems([clip(215, 216)], earlier) == []
    assert agent_cut.seam_notes([clip(215, 216)], earlier) == []


def test_look_song_gives_chapters_that_meet_on_beats(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from clipflow.contracts.music import MusicAnalysis

    beats = [dict(time=round(0.5 * i, 2), strength=1.0) for i in range(0, 200)]
    music = MusicAnalysis.model_validate(dict(file_path="s.mp3", duration=95.3, bpm=120.0, beats=beats,
                                              onsets=[], best_start=0.0, best_end=20.0))
    calls = []

    def analyze(path, target_window):
        calls.append(path)
        return SimpleNamespace(music=music, activity=SimpleNamespace(reason="silent", samples=[], unreliable_ranges=[]))

    monkeypatch.setattr("clipflow.application.editing.timing.analyze_music_with_activity", analyze)
    monkeypatch.setattr("clipflow.catalog.fingerprint_source", lambda path: "a" * 64)
    song = agent_cut.look_song("s.mp3", tmp_path / "song")
    chapters = song["chapters"]
    assert len(chapters) == 4 and chapters[0]["music_start"] == 0.0
    for a, b in zip(chapters, chapters[1:]):
        assert abs(a["music_start"] + a["duration"] - b["music_start"]) < 1e-6
        assert b["music_start"] * 2 == int(b["music_start"] * 2)  # on a 0.5 s beat
        assert 15 <= a["duration"] <= 30
    assert abs(chapters[-1]["music_start"] + chapters[-1]["duration"] - 95.3) < 1e-3
    assert (tmp_path / "song" / "music.json").is_file()
    assert agent_cut.look_song("s.mp3", tmp_path / "song") == song and len(calls) == 1


def test_apply_cut_joins_chapters_with_their_voices(monkeypatch, tmp_path):
    import json

    (tmp_path / "a").mkdir()
    first, rendered = apply_fixture(monkeypatch, tmp_path / "a", lambda *args: None)
    second_dir = tmp_path / "b"
    second_dir.mkdir()
    second = second_dir / "cut.edit_plan.json"
    second.write_text(json.dumps(dict(music_path="song.mp3", music_start=44.0, music_end=48.0, clips=[
        dict(asset_path="v.mp4", source_start=20.0, source_end=24.0, timeline_start=44.0, timeline_end=48.0)])))
    reviewed(second, ["clip 0: only a hand"])
    result = agent_cut.apply_cut([first, second], catalog=tmp_path / "c.sqlite3", output_dir=tmp_path / "song")
    joined = rendered[0]
    assert (joined.music_start, joined.music_end, len(joined.clips)) == (40.0, 48.0, 2)
    assert [o.timeline_start for o in joined.dialogue_overlays] == [40.5]
    assert result["open_problems"] == ["chapter 0: clip 0 goes back",
                                       "chapter 1: clip 0: only a hand"]
    assert result["preview"].endswith("song.final.mp4") and result["plan"].endswith("song.final.edit_plan.json")


def test_infeasible_diagnosis_names_where_the_chain_breaks():
    from clipflow.planning.sequence_timing import infeasible_diagnosis

    points = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert infeasible_diagnosis(points, [2.0, 0.6], 0.5).startswith("clip 1 (0.60 s) is shorter than the gap")
    assert infeasible_diagnosis(points, [1.0, 1.0], 0.5).startswith(
        "the shots fill 2.0 of 4.0 s on the music's cuts; add about 2.0 s")
    assert infeasible_diagnosis(points, [3.0, 3.0, 3.0, 3.0, 3.0], 1.0) == "the music ends before clip 4; remove 1 shot(s)"


def test_timing_raises_infeasible_with_a_diagnosis():
    import pytest

    from clipflow.contracts.music import MusicAnalysis
    from clipflow.planning.sequence_timing import TimingInfeasible, time_ordered_sequence

    beats = [dict(time=float(t), strength=1.0) for t in range(0, 11)]
    music = MusicAnalysis.model_validate(dict(file_path="s.mp3", duration=10, bpm=60, beats=beats, onsets=[],
                                              best_start=0.0, best_end=10.0))
    # 0.7 s and 9.5 s of footage fill 10 s in total, but no beat is 0.7 s after the start.
    with pytest.raises(TimingInfeasible) as caught:
        time_ordered_sequence(music, [[(0.0, 0.75)], [(20.0, 29.6)]], duration=10, min_hold=0.5,
                              fixed_start=0.0)
    assert str(caught.value).startswith("No music-event assignment fits")
    assert caught.value.diagnosis.startswith("clip 0 (0.72 s) is shorter than the gap")


def test_quiet_shift_moves_inside_the_shot_or_gives_up():
    moved = agent_cut.quiet_shift(timed(0, 2, 10, 12), (8.0, 20.0), [(9.0, 13.0)])
    assert (moved["source_start"], moved["source_end"]) == (13.0, 15.0)
    assert agent_cut.quiet_shift(timed(0, 2, 10, 12), (9.0, 13.5), [(9.0, 13.0)]) is None


def test_still_under_loud_names_long_frozen_shots_in_loud_music():
    energy = [dict(start=0, end=5, level=9), dict(start=5, end=10, level=2)]
    clips = [timed(0, 4, 0, 4), timed(5, 9, 10, 14), timed(4, 5, 20, 21)]
    problems = agent_cut.still_under_loud(clips, [0.0, 0.0, 0.0], energy)
    assert problems == ["clip 0 holds a still shot 4.0 s while the music is loud (level 9); a moving shot or one "
                        "more cut may fit better"]
    assert agent_cut.still_under_loud(clips, [0.5, 0.0, 0.0], energy) == []
    # A line over the clip: its speaker may hold still while the music is ducked.
    line = dict(line=0, at_clip=0, at=0.5, duration=3.0)
    assert agent_cut.still_under_loud(clips, [0.0, 0.0, 0.0], energy, [line]) == []


def test_jobs_journal_records_a_call(tmp_path):
    import json

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    jobs = EditJobs(Workspace(tmp_path), operations=object())
    jobs._journal("look_source", start=0, end=10, shots=3)
    line = json.loads((tmp_path / "output" / "mcp" / "agent-cut.log.jsonl").read_text(encoding="utf-8"))
    assert (line["tool"], line["shots"]) == ("look_source", 3)


def test_source_used_shows_span_so_far_and_source_left():
    clip = lambda a, b: dict(source_start=a, source_end=b)
    first = agent_cut.source_used([clip(10.0, 12.0), clip(20.0, 25.04)], [], 100.0)
    assert first == dict(earlier=None, this=[10.0, 25.0], left_after=75.0)
    later = agent_cut.source_used([clip(5.0, 8.0)], [[clip(30.0, 40.0)], [clip(50.0, 60.0)]], 100.0)
    assert later == dict(earlier=[30.0, 60.0], this=[5.0, 8.0], left_after=40.0)


def _snapshot(*ranges):
    return {"shots": [{"shot_id": f"s{i}", "candidate": dict(source_start=a, source_end=b)}
                      for i, (a, b) in enumerate(ranges)]}


def test_plan_problems_check_edges_footage_and_order():
    snap = _snapshot((0.0, 30.0), (30.0, 60.0), (60.0, 70.0))
    told = dict(story="the ambush", needs=["Rival close-up", "the knife", "the fall"])
    good = [dict(told, music_start=0.0, duration=20.0, source=[0.0, 30.0]),
            dict(told, music_start=20.0, duration=20.0, source=[30.0, 60.0])]
    assert agent_cut.plan_problems(good, 40.0, snap) == []
    gap = [good[0], dict(good[1], music_start=21.0)]
    assert agent_cut.plan_problems(gap, 41.0, snap) == ["chapter 1 starts at 21.00 s; the previous one ends at 20.00 s"]
    thin = [good[0], dict(good[1], source=[60.0, 70.0])]
    assert agent_cut.plan_problems(thin, 40.0, snap)[0].startswith("chapter 1: source 60-70 holds 10.0 s")
    back = [dict(good[0], source=[30.0, 60.0]), dict(good[1], source=[0.0, 30.0])]
    # Going back in the source is a note for the agent, never a problem that blocks the plan.
    assert agent_cut.plan_problems(back, 40.0, snap) == []
    assert agent_cut.plan_notes(back)[0].startswith("chapter 1 starts before chapter 0 in the source")
    assert agent_cut.plan_notes([back[0], dict(back[1], flashback=True)]) == []
    assert agent_cut.plan_problems(good, 39.0, snap) == ["chapters end at 40.00 s; the song lasts 39.00 s"]


def test_a_plan_says_what_each_chapter_shows_and_why_a_window():
    snap = _snapshot((0.0, 30.0), (30.0, 60.0))
    window = [dict(music_start=10.0, duration=20.0, source=[0.0, 60.0])]
    assert agent_cut.plan_problems(window, 45.0, snap) == [
        "the plan covers 10.00-30.00 s of the 45.00 s song; say in why why this window, or plan the whole song",
    ]
    assert agent_cut.plan_problems(window, 45.0, snap, why="the chorus") == []


def test_off_plan_names_clips_outside_the_range():
    clips = [dict(source_start=10.0, source_end=12.0), dict(source_start=5.0, source_end=7.0)]
    assert agent_cut.off_plan(clips, (9.0, 20.0)) == [
        "clip 1 (source 5.0) is outside this chapter's planned range 9-20; follow the plan or change it with plan_song"]


@pytest.mark.parametrize("case", ["retain_a", "retain_b", "replace_b", "during_plan"])
def test_song_plan_scope(case, monkeypatch, tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    def plan(video, chapters, *, brief, **kwargs):
        if case == "during_plan" and video == b:
            b.write_bytes(b"changed")
        return dict(status="ok", problems=[], why="", brief=brief, chapters=chapters)

    song, a, b = (tmp_path / name for name in ("s.mp3", "a.mp4", "b.mp4"))
    for path in (song, a, b):
        path.write_bytes(path.stem.encode())
    monkeypatch.setattr(agent_cut, "look_song", lambda *args: {})
    monkeypatch.setattr(agent_cut, "plan_song", plan)
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    directory = jobs._song_dir(song)
    directory.mkdir(parents=True)
    (directory / "song.json").write_text("{}")
    chapters = [dict(music_start=0, duration=20, source=[30, 60])]
    jobs.plan_song(a.name, song.name, "A", chapters)
    if case == "during_plan":
        with pytest.raises(ValueError, match="changed"):
            jobs.plan_song(b.name, song.name, "B", chapters)
        return
    jobs.plan_song(b.name, song.name, "B", chapters)
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    if case == "replace_b":
        b.write_bytes(b"changed")
        assert jobs._planned_chapter(song, b, 0, 20) is None
    else:
        source = a if case == "retain_a" else b
        assert jobs._planned_chapter(song, source, 0, 20)["brief"] == source.stem.upper()


def test_jobs_plan_song_keeps_the_plan_for_try_cut(monkeypatch, tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "s.mp3").write_bytes(b"s")
    monkeypatch.setattr(agent_cut, "look_song", lambda audio, directory: dict(chapters=[dict(music_start=0.0, duration=20.0)]))
    monkeypatch.setattr(agent_cut, "plan_song", lambda video, chapters, catalog, song, brief, why, **kw: dict(
        status="ok", problems=[], brief=brief, why=why,
        chapters=[dict(music_start=0.0, duration=20.0, source=[30.0, 60.0], needs=["a", "b", "c"])]))
    seen = {}
    monkeypatch.setattr(agent_cut, "try_cut", lambda *a, **k: seen.update(k) or dict(status="ok", problems=[]))
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    chapters = [dict(music_start=0, duration=20, source=[30, 60])]
    with pytest.raises(ValueError, match="call look_song first"):
        jobs.plan_song("v.mp4", "s.mp3", "Rival", chapters)
    (jobs._song_dir(tmp_path / "s.mp3") / "song.json").parent.mkdir(parents=True)
    (jobs._song_dir(tmp_path / "s.mp3") / "song.json").write_text("{}")
    for brief in ("", " ", "x" * 2001):
        with pytest.raises(ValueError, match="Brief must contain 1-2000 characters"):
            jobs.plan_song("v.mp4", "s.mp3", brief, chapters)
    assert jobs.plan_song("v.mp4", "s.mp3", "Rival", chapters)["status"] == "ok"
    jobs.try_cut("v.mp4", ["a"], [0], "s.mp3", 0.0, 20.0)
    assert seen["chapter"] == dict(music_start=0.0, duration=20.0, source=[30.0, 60.0], needs=["a", "b", "c"],
                                   brief="Rival", plan_status="ok")
    assert seen["needs"] == [0]
    assert seen["own_lines"] is False and seen["events"] is None
    assert seen["auto_shift"] is False
    assert "speeds" not in seen
    jobs.try_cut("v.mp4", ["a"], [0], "s.mp3", 0.0, 20.0, speeds=[0.5])
    assert seen["speeds"] == [0.5]
    events = [dict(clip=0, source_event=12, target_beat=20.5)]
    jobs.try_cut("v.mp4", ["a"], [0], "s.mp3", 20.0, 20.0, own_lines=True, auto_shift=True, events=events)
    assert seen["auto_shift"] is True
    assert seen["events"] == events
    assert seen["own_lines"] is True
    assert seen["chapter"] is None
    jobs.try_cut("v.mp4", ["a"], [0], "s.mp3", 0.0, 15.0)
    assert seen["chapter"] is None


def test_try_cut_gives_each_clip_its_need_and_names_unused_needs(monkeypatch, tmp_path):
    import clipflow.catalog as catalog

    snapshot = dict(shots=[shot("aaaaaaaa1", 0.0, 4.0), shot("bbbbbbbb2", 4.0, 8.0)])
    clips = [dict(asset_path="v.mp4", source_start=0.5, source_end=3.5, timeline_start=0.0, timeline_end=3.0),
             dict(asset_path="v.mp4", source_start=4.5, source_end=7.5, timeline_start=3.0, timeline_end=6.0)]
    made = {}

    def free_edit(*args, **kwargs):
        made.update(kwargs)
        (tmp_path / "cut.edit_plan.json").write_text(json.dumps(dict(clips=clips)))
        return dict(plan=str(tmp_path / "cut.edit_plan.json"))

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return snapshot

    monkeypatch.setattr("clipflow.application.steps.free_edit", free_edit)
    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "load_transcript", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda spans: [])
    chapter = dict(brief="Rival", story="the ambush", needs=["Rival close-up", "the knife", "the fall"],
                   source=[0.0, 60.0])
    result = agent_cut.try_cut("v.mp4", ["bbbbbbbb", "aaaaaaaa"], "a.mp3", tmp_path / "cut.mp4", music_start=0,
                               duration=6, catalog=tmp_path / "c.sqlite3", chapter=chapter, needs=[2, 0])
    assert made["brief"] == "Rival" and made["purposes"] == ["the fall", "Rival close-up"]
    assert [c["need"] for c in result["clips"]] == ["Rival close-up", "the fall"]
    assert result["problems"] == ['need 1 ("the knife") has no shot; add one or change the plan with plan_song']
    assert (result["brief"], result["story"]) == ("Rival", "the ambush")
    saved = json.loads((tmp_path / "cut.chapter.json").read_text(encoding="utf-8"))
    assert saved["clip_needs"] == [0, 2]


def test_cut_sheets_sample_start_middle_and_end_of_each_clip(monkeypatch):
    import clipflow.scenes as scenes
    from clipflow.scenes.adapters import cards as cards_module

    seen = {}

    def fake_cards(candidates, labels, sample_times):
        seen["times"] = [sample_times(c, 25.0) for c in candidates]
        seen["labels"] = labels
        return list(range(len(candidates)))

    monkeypatch.setattr(scenes, "create_scene_cards", fake_cards, raising=False)
    monkeypatch.setattr(cards_module, "compose_batch_sheet", lambda cards: bytes(len(cards)))
    sheets = agent_cut.cut_sheets([("v.mp4", 10.0, 12.0)] * 12)
    assert [len(s) for s in sheets] == [10, 2]
    assert seen["times"][0] == (10.04, 11.0, 11.96)
    assert seen["labels"] == ("START", "MIDDLE", "END")


def test_a_silent_talking_clip_is_offered_its_line_its_quiet_part_or_another_shot():
    clips = [timed(0, 4, 10, 14)]
    problems, _ = agent_cut.cut_findings(clips, [(10.0, 12.0)], spoken=[(7, 9.5, 10.5), (8, 10.6, 11.8), (9, 20, 21)])
    assert problems == ['clip 0 talks in the source (50%) and is silent here: give it its line ({"segments": [7, 8], '
                        '"at_clip": 0}), trim it to its quiet part (12.00-14.00 s), or pick another shot; '
                        "verify visible speech in motion with check_cut"]
    # A breath or a short word is not a sentence: no problem.
    assert agent_cut.cut_findings([timed(0, 1, 10, 11)], [(10.0, 10.45)])[0] == []
    assert agent_cut.cut_findings([timed(0, 4, 10, 14)], [(10.0, 11.0)])[0] == []  # 25% of the clip
    assert agent_cut.quiet_part(10, 14, [(10.5, 11.0), (13.8, 14.0)]) == (11.0, 13.8)
    assert agent_cut.quiet_part(10, 11, [(10.2, 10.9)]) is None


def test_jobs_apply_cut_waits_for_open_problems_or_a_reason_to_keep_them(monkeypatch, tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    runs = []
    for name in ("cut-a", "cut-b"):
        run = tmp_path / "output" / "mcp" / name
        run.mkdir(parents=True)
        (run / "cut.edit_plan.json").write_text("{}")
        runs.append(run)
    (runs[0] / "cut.check.json").write_text(json.dumps(dict(problems=["line 1 ends 0.1 s after the edit"])))
    (runs[0] / "cut.seen.json").write_text(json.dumps(dict(problems=[])))
    plans = [str(r / "cut.edit_plan.json") for r in runs]
    monkeypatch.setattr(agent_cut, "apply_cut", lambda *a, **k: _render_fixture(k["output_dir"]))
    jobs = EditJobs(Workspace(tmp_path), operations=object())

    state = jobs.apply_cut(plans=plans)
    assert state["state"] == "open" and state["open_problems"] == [
        "chapter 0: line 1 ends 0.1 s after the edit",
        "chapter 1: not checked: call check_cut and answer it clip by clip"]
    (runs[1] / "cut.seen.json").write_text(json.dumps(dict(problems=[])))
    unexplained = [dict(chapter=0, problem="line 1 ends 0.1 s after the edit", why=" ")]
    assert jobs.apply_cut(plans=plans, keep=unexplained)["state"] == "open"
    kept = [dict(chapter=0, problem="line 1 ends 0.1 s after the edit", why="the song fades there")]
    assert jobs.apply_cut(plans=plans, keep=kept)["state"] in ("rendering", "done")
    with jobs._condition:
        assert jobs._condition.wait_for(lambda: not jobs._cuts, timeout=5)


def test_plan_song_marks_the_last_chapter_as_the_ending(monkeypatch):
    import clipflow.catalog as catalog

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return _moment_snapshot()

    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)

    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    moment = lambda sid, role: dict(shot=sid, saw="close: the rival's face", role=role, over=[])
    first = [moment("shot00000", "Rival close-up"), moment("shot00001", "the knife"), moment("shot00002", "a look")]
    second = [moment("shot00003", "the run"), moment("shot00004", "the fall"), moment("shot00005", "he walks away")]
    song = dict(chapters=[dict(music_start=0.0, duration=20.0), dict(music_start=20.0, duration=20.0)])
    result = agent_cut.plan_song("v.mp4", [dict(story="the ambush", moments=first, music_start=0.0, duration=20.0,
                                                source=[0.0, 30.0]),
                                           dict(story="the escape", moments=second, music_start=20.0, duration=20.0,
                                                source=[30.0, 60.0])],
                                 catalog="c.sqlite3", song=song, brief="Rival")
    assert result["status"] == "ok"
    assert [c.get("final", False) for c in result["chapters"]] == [False, True]
    assert result["chapters"][1]["needs"] == ["the run", "the fall", "he walks away"]


def test_ending_problems_check_only_the_planned_ending():
    needs = ["Rival close-up", "the knife", "he walks away"]
    assert agent_cut.ending_problems([0, 2], needs) == []
    assert agent_cut.ending_problems([2, 1], needs) == [
        'the edit ends with this chapter: its last shot must show the ending, need 2 ("he walks away")']


def test_try_cut_respects_short_endings_and_checks_the_last_need(monkeypatch, tmp_path):
    import clipflow.catalog as catalog

    snapshot = dict(shots=[shot("aaaaaaaa1", 0.0, 4.0), shot("bbbbbbbb2", 4.0, 8.0)])
    clips = [dict(asset_path="v.mp4", source_start=0.5, source_end=3.5, timeline_start=0.0, timeline_end=3.0),
             dict(asset_path="v.mp4", source_start=4.5, source_end=5.5, timeline_start=3.0, timeline_end=4.0)]
    made = {}

    def free_edit(video, shots, audio, output, **kwargs):
        made.update(kwargs)
        plan = output.with_suffix(".edit_plan.json")
        plan.write_text(json.dumps(dict(clips=clips)))
        assembly = output.with_suffix(".assembly.json")
        assembly.write_text(json.dumps(dict(holds=kwargs.get("holds"))))
        return dict(plan=str(plan), assembly=str(assembly))

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return snapshot

    monkeypatch.setattr("clipflow.application.steps.free_edit", free_edit)
    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "load_transcript", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda spans: [])
    chapter = dict(brief="Rival", story="the ambush", needs=["Rival close-up", "he walks away"], source=[0.0, 60.0])
    middle = agent_cut.try_cut("v.mp4", ["aaaaaaaa", "bbbbbbbb"], "a.mp3", tmp_path / "middle.mp4", music_start=0,
                               duration=4, catalog=tmp_path / "c.sqlite3", chapter=chapter, needs=[0, 1])
    assert "final_hold" not in made and middle["problems"] == []
    short = agent_cut.try_cut("v.mp4", ["aaaaaaaa", "bbbbbbbb"], "a.mp3", tmp_path / "short.mp4", music_start=0,
                              duration=4, catalog=tmp_path / "c.sqlite3", chapter=dict(chapter, final=True),
                              needs=[0, 1], holds=[3.0, 1.0])
    assert "final_hold" not in made and made["holds"] == [3.0, 1.0]
    assert short["problems"] == []
    last = agent_cut.try_cut("v.mp4", ["aaaaaaaa", "bbbbbbbb"], "a.mp3", tmp_path / "last.mp4", music_start=0,
                             duration=4, catalog=tmp_path / "c.sqlite3", chapter=dict(chapter, final=True),
                             needs=[1, 0])
    assert last["problems"] == [
        'the edit ends with this chapter: its last shot must show the ending, need 1 ("he walks away")']
    assert json.loads((tmp_path / "last.chapter.json").read_text(encoding="utf-8"))["final"] is True


@pytest.mark.parametrize("muted", [[], [(10, 14)], [(1, 2)]])
@pytest.mark.parametrize("timing", [
    dict(speeds=[0.25, 0.5], ramps=[dict(clip=0, entry=1.5, exit=0.5)]),
    dict(retiming=[dict(clip=0, speed=0.25, entry=1.5, exit=0.5), dict(clip=1, speed=0.5)]),
    dict(retiming=[dict(clip=0, speed=0.25, interpolation="rife"), dict(clip=1, speed=0.5, interpolation="rife")]),
])
def test_try_cut_resolves_inherited_dialogue_before_timing(monkeypatch, tmp_path, muted, timing):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import clipflow.catalog as catalog

    snapshot = dict(shots=[shot("aaaaaaaa1", 0, 5), shot("bbbbbbbb2", 10, 14)])
    database = SimpleNamespace(get_source_analysis=lambda *args: snapshot)
    monkeypatch.setattr(catalog, "SourceCatalog", lambda path: nullcontext(database))
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "source_speech", lambda *args: [(1, 2)])
    monkeypatch.setattr(agent_cut, "load_transcript", lambda *args: SimpleNamespace(segments=[]))
    monkeypatch.setattr(agent_cut, "line_spans", lambda analysis, lines: [
        dict(line=0, at_clip=lines[0]["at_clip"], text="Hello", source_start=1, source_end=2, duration=1)
    ])
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda spans: [])
    monkeypatch.setattr(agent_cut, "clear_edges", lambda clip, *args: (clip, None))
    monkeypatch.setattr(agent_cut, "muted_spans", lambda video: muted)

    def free_edit(video, shots, audio, output, **kwargs):
        assert kwargs["speeds"] == [1.0, 0.5]
        clips = [dict(timed(0, 2, 1, 3), speed=1.0, asset_path=video),
                 dict(timed(2, 4, 10, 11), speed=0.5, asset_path=video)]
        plan = output.with_suffix(".edit_plan.json")
        plan.write_text(json.dumps(dict(clips=clips)))
        return dict(plan=str(plan))

    monkeypatch.setattr("clipflow.application.steps.free_edit", free_edit)
    chapter = dict(needs=["speaker", "reaction"], source=[0, 14], moments=[
        dict(shot="aaaaaaaa", saw="speaker", line=[0, 0]), dict(shot="bbbbbbbb", saw="reaction")
    ])
    result = agent_cut.try_cut("v.mp4", None, "m.mp3", tmp_path / "cut.mp4", music_start=0,
                               duration=4, catalog=tmp_path / "c.sqlite3", chapter=chapter,
                               own_lines=False, **timing)
    if muted == [(1, 2)]:
        assert result["plan"] is None and "line 0 has no source audio" in result["problems"][0]
        return
    assert result["status"] == "ok"
    assert any("clip 1 overlaps a part with no sound" in note for note in result["notes"]) == bool(muted)
    assert "ramp" not in result["clips"][0]
    if timing.get("retiming") and "interpolation" in timing["retiming"][1]:
        saved = json.loads((tmp_path / "cut.edit_plan.json").read_text())["clips"]
        assert saved[1]["interpolation"] == "rife" and saved[1]["time_map"]
        assert not saved[0].get("time_map")
        assert "picture_review" not in result
    else:
        assert result["picture_review"]["constant_slow_clips"] == [1]
    assert [(c["requested_speed"], c["speed"]) for c in result["clips"]] == [(0.25, 1.0), (0.5, 0.5)]
    assert any("restored from 0.25x to 1.0x" in note for note in result["notes"])


def test_try_cut_keeps_clips_inside_the_trim_and_notes_back_jumps(monkeypatch, tmp_path):
    import clipflow.catalog as catalog

    snapshot = dict(shots=[shot("aaaaaaaa1", 0.0, 10.0), shot("bbbbbbbb2", 20.0, 30.0)])
    # Clip 1 starts at the trim's in point, where someone talks until 6 s.
    clips = [dict(asset_path="v.mp4", source_start=22.0, source_end=24.0, timeline_start=0.0, timeline_end=2.0),
             dict(asset_path="v.mp4", source_start=2.5, source_end=4.5, timeline_start=2.0, timeline_end=4.0)]
    made = {}

    def free_edit(video, shots, audio, output, **kwargs):
        made.update(kwargs)
        plan = output.with_suffix(".edit_plan.json")
        plan.write_text(json.dumps(dict(clips=clips)))
        return dict(plan=str(plan))

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return snapshot

    monkeypatch.setattr("clipflow.application.steps.free_edit", free_edit)
    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: [(2.5, 6.0)])
    monkeypatch.setattr(agent_cut, "load_transcript", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda spans: [])
    chapter = dict(brief="Rival", story="the ambush", needs=["Rival close-up", "the knife"], source=[0.0, 60.0])
    result = agent_cut.try_cut("v.mp4", ["bbbbbbbb", "aaaaaaaa"], "a.mp3", tmp_path / "cut.mp4", music_start=0,
                               duration=4, catalog=tmp_path / "c.sqlite3", chapter=chapter, needs=[0, 1],
                               trims=[None, [2.5, 8.1]], auto_shift=True)
    assert made["trims"] == [None, [2.5, 8.1]]
    # The quiet piece 0-2.5 s lies outside the trim (say a caption); the clip moves to 6-8 s instead.
    assert result["clips"][1]["source"] == [6.0, 8.0] and result["fixed"] == ["clip 1 moved to a quiet part of its shot"]
    assert result["problems"] == [] and result["status"] == "ok"
    assert result["notes"] == [
        "clip 1 goes back 16.0 s in the source; make sure it does not contradict what the viewer already saw"]
    check = json.loads((tmp_path / "cut.check.json").read_text(encoding="utf-8"))
    assert check["problems"] == [] and check["range_indices"] == []
    def inner_cuts(path, start, end, edge):
        return [23.9] if start < 23.9 < end else []

    monkeypatch.setattr("clipflow.scenes.find_inner_cuts", inner_cuts)
    for name, options in (("default", {}), ("off", {"auto_shift": False}), ("on", {"auto_shift": True})):
        trial = agent_cut.try_cut("v.mp4", ["bbbbbbbb", "aaaaaaaa"], "a.mp3", tmp_path / f"{name}.mp4",
                                  music_start=0, duration=4, catalog=tmp_path / "c.sqlite3",
                                  chapter=chapter, needs=[0, 1], trims=[None, [2.5, 8.1]], **options)
        expected = [[21.8, 23.8], [6.0, 8.0]] if name == "on" else [[22.0, 24.0], [2.5, 4.5]]
        assert [c["source"] for c in trial["clips"]] == expected
        saved_clips = json.loads((tmp_path / f"{name}.edit_plan.json").read_text(encoding="utf8"))["clips"]
        assert [[round(c[key], 2) for key in ("source_start", "source_end")] for c in saved_clips] == expected
        assert len(trial["fixed"]) == (2 if name == "on" else 0)
        assert any("flicker" in note for note in trial["notes"]) == (name != "on")
        warnings = trial.get("dialogue_diagnostics", [])
        assert any("talks in the source" in issue["message"] for issue in warnings) == (name != "on")
        assert not any("talks in the source" in issue for issue in trial["problems"])

    outside = agent_cut.try_cut("v.mp4", ["bbbbbbbb", "aaaaaaaa"], "a.mp3", tmp_path / "outside.mp4",
                                music_start=0, duration=4, catalog=tmp_path / "c.sqlite3",
                                chapter=dict(chapter, source=[10.0, 60.0]), needs=[0, 1],
                                trims=[None, [2.5, 8.1]], auto_shift=True)
    saved = json.loads((tmp_path / "outside.check.json").read_text(encoding="utf-8"))
    assert saved["range_indices"] == [0] and saved["problems"] == outside["problems"]


def test_look_source_shows_shot_edges_when_zoomed_in(monkeypatch, tmp_path):
    import clipflow.catalog as catalog

    many = dict(shots=[shot(f"s{i:011d}", float(i), i + 1.0) for i in range(60)])
    many["shots"][10]["candidate"]["peak_motion_time"] = 10.4
    many["shots"][10]["motion_profile"] = {"samples": [{"time": 10.4, "score": 0.8}]}

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return many

    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "frame_sheets", lambda spans: [b"middle"] * len(spans))
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda spans: [b"edges"] * len(spans))
    whole = agent_cut.look_source("v.mp4", 0, 60, catalog=tmp_path / "c.sqlite3")
    assert whole["thinned"] and whole["frames"] == "middle" and set(whole["sheets"]) == {b"middle"}
    zoomed = agent_cut.look_source("v.mp4", 10, 15, catalog=tmp_path / "c.sqlite3")
    assert zoomed["shots"][0]["peak_motion_time"] == 10.4
    assert zoomed["shots"][0]["motion_sample_count"] == 1
    assert zoomed["shots"][1]["peak_motion_time"] is None
    assert zoomed["shots"][1]["motion_sample_count"] == 0
    assert not zoomed["thinned"] and zoomed["frames"] == "start, middle, end"
    assert zoomed["sheets"] == [b"edges"] * 5


def test_shot_frame_times_span_the_shot_and_stay_off_the_next_one():
    times = agent_cut.shot_frame_times(10.0, 12.05, 5)
    assert times == [10.0, 10.5, 11.0, 11.5, 12.0]
    assert agent_cut.shot_frame_times(3.0, 3.02, 4) == [3.0] * 4


def _one_shot_catalog(monkeypatch):
    import clipflow.catalog as catalog

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            item = shot("abcdef0123456789", 4.0, 6.05)
            item["motion_profile"] = {"samples": [
                {"time": 4.5, "score": 0.12567}, {"time": 5.0, "score": 0.8},
            ]}
            return dict(shots=[item])

    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "load_transcript", lambda database, source_id: None)


def test_look_shot_times_a_shot_and_passes_size_and_crop(monkeypatch, tmp_path):
    import clipflow.scenes as scenes

    _one_shot_catalog(monkeypatch)
    seen = {}

    def sheets(path, times, **kwargs):
        seen.update(path=path, times=times, **kwargs)
        return [b"sheet"]

    monkeypatch.setattr(scenes, "create_timed_frame_sheets", sheets)
    monkeypatch.setattr(scenes, "find_inner_cuts", lambda path, start, end: [5.0])
    result = agent_cut.look_shot("v.mp4", catalog=tmp_path / "c.sqlite3", shot="abcdef01", frames=5,
                                 size="large", crop=[0, 0.7, 1, 1])
    assert result["shot"] == "abcdef012345" and result["range"] == [4.0, 6.05]
    assert [f["time"] for f in result["frames"]] == [4.0, 4.5, 5.0, 5.5, 6.0]
    assert seen["path"] == "v.mp4" and seen["crop"] == [0, 0.7, 1, 1] and seen["per_sheet"] == 4
    assert result["cuts"] == [5.0]
    assert "split" in result["picture_review"]["timing"]
    assert "segment_mask" in result["picture_review"]["focus"]
    assert result["motion_samples"] == [[4.5, 0.1257], [5.0, 0.8]]
    ranged = agent_cut.look_shot("v.mp4", catalog=tmp_path / "c.sqlite3", start=1, end=2.05, frames=4)
    assert ranged["shot"] is None and ranged["range"] == [1.0, 2.05] and seen["crop"] is None
    assert ranged["motion_samples"] == []
    window = agent_cut.look_shot("v.mp4", catalog=tmp_path / "c.sqlite3", start=4.5, end=5.0)
    assert window["motion_samples"] == [[4.5, 0.1257]]


@pytest.mark.parametrize("kwargs, message", [
    (dict(), "either shot or start"),
    (dict(shot="abcdef01", start=0, end=1), "either shot or start"),
    (dict(shot="abcdef01", frames=3), "frames"),
    (dict(shot="abcdef01", frames=8.0), "frames"),
    (dict(shot="abcdef01", size="huge"), "size"),
    (dict(shot="abcdef01", crop=[0, 0, 0.05, 1]), "crop"),
    (dict(shot="abcdef01", crop=[0, 0, 1]), "crop"),
    (dict(start=0, end=31), "at most 30"),
    (dict(start=5, end=5), "at most 30"),
])
def test_look_shot_rejects_bad_requests(monkeypatch, tmp_path, kwargs, message):
    _one_shot_catalog(monkeypatch)
    with pytest.raises(ValueError, match=message):
        agent_cut.look_shot("v.mp4", catalog=tmp_path / "c.sqlite3", **kwargs)


def test_timed_frame_sheets_group_frames_and_crop_enlarges(tmp_path):
    import cv2
    import numpy as np

    from clipflow.scenes import create_timed_frame_sheets

    path = tmp_path / "half.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 90))
    frame = np.zeros((90, 160, 3), np.uint8)
    frame[45:] = 255  # bottom half white
    for _ in range(30):
        writer.write(frame)
    writer.release()
    times = [0.1 * k for k in range(10)]
    small = create_timed_frame_sheets(str(path), times)
    large = create_timed_frame_sheets(str(path), times, column_width=640, columns=2, per_sheet=4)
    assert len(small) == 1 and len(large) == 3
    whole = cv2.imdecode(np.frombuffer(small[0], np.uint8), cv2.IMREAD_GRAYSCALE)
    cropped = cv2.imdecode(np.frombuffer(create_timed_frame_sheets(str(path), times[:1], crop=[0, 0.5, 1, 1])[0],
                                         np.uint8), cv2.IMREAD_GRAYSCALE)
    # A tile: 4 px border, 44 px header band, then the picture; the crop keeps only the white half.
    assert whole[4 + 44 + 10, 10] < 60 and cropped[4 + 44 + 10, 10] > 200


def _hits_music():
    from clipflow.contracts.music import BeatPoint, MusicAnalysis

    beats = [BeatPoint(time=t * 0.5, accent_score=0.1 + 0.01 * t, is_downbeat=False) for t in range(40)]
    onsets = [BeatPoint(time=t * 0.5 + 0.25, accent_score=0.9 if t == 4 else 0.05, is_downbeat=False)
              for t in range(40)]
    return MusicAnalysis(file_path="a.mp3", duration=20.0, bpm=120.0, beats=beats, onsets=onsets,
                         best_start=0.0, best_end=20.0)


def test_song_hits_rank_beats_and_list_only_strong_off_beat_hits():
    hits = agent_cut.song_hits(_hits_music(), 2.0, 4.0)
    assert [b["time"] for b in hits["beats"]] == [2.0, 2.5, 3.0, 3.5]
    strengths = [b["strength"] for b in hits["beats"]]
    assert strengths == sorted(strengths) and all(0 <= s <= 9 for s in strengths)
    assert hits["hits"] == [dict(time=2.25, strength=9)] and hits["bpm"] == 120.0


def test_activity_window_preserves_bounds_and_previous_energy():
    from types import SimpleNamespace

    samples = [SimpleNamespace(start=i, end=i+1, energy_db=-15+i, bass_db=3, onset_count=2)
               for i in range(3)]
    activity = SimpleNamespace(reason="beat_gap,bass_unavailable", samples=samples,
                               unreliable_ranges=[(0, 1), (2, 3)])
    data = agent_cut._activity_data(activity, "a")
    result = agent_cut.activity_window(data, 1, 2.5)
    assert result["track_reason"] == activity.reason
    assert result["beat_gaps"] == [[2, 3]]
    assert result["intervals"] == [[1, 2, -14, 1, None, 2, 2], [2, 3, -13, 1, None, 2, 2]]
    assert agent_cut.activity_window(data, 0, 1)["intervals"] == [[0, 1, -15, None, None, 2, 2]]


def test_look_song_reuses_activity_and_upgrades_old_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace

    audio = tmp_path / "track.wav"
    audio.write_bytes(b"fixture")
    sample = SimpleNamespace(start=0, end=2, energy_db=-10, bass_db=4, onset_count=3)
    activity = SimpleNamespace(reason="ok", samples=[sample], unreliable_ranges=[])
    calls = []

    def analyze(path, target_window):
        calls.append(path)
        return SimpleNamespace(music=_hits_music(), activity=activity)

    monkeypatch.setattr("clipflow.application.editing.timing.analyze_music_with_activity", analyze)
    folder = tmp_path / "cache"
    summary = agent_cut.look_song(audio, folder)
    assert "activity" not in summary
    first = agent_cut.look_song(audio, folder, 0, 1)
    assert first["activity"]["intervals"] == [[0, 2, -10, None, 4, 3, 1.5]]
    assert len(calls) == 1
    cache = folder / "activity-v1.json"
    legacy = json.loads(cache.read_text())
    legacy.pop("tempo_checked")
    for count, content in enumerate([json.dumps(legacy), None, "{", '{"audio_sha256":"wrong"}'], 2):
        if content is None:
            cache.unlink()
        else:
            cache.write_text(content)
        assert agent_cut.look_song(audio, folder, 0, 1) == first
        assert agent_cut.look_song(audio, folder, 0, 1) == first
        assert len(calls) == count


@pytest.mark.parametrize("count", [0, 1, 2])
def test_old_song_summary_checks_pulse_without_reanalysis_or_rewriting(tmp_path, count):
    summary = tmp_path / "song.json"
    old = dict(energy=[dict(start=0, end=5, level=4, beats=True)])
    summary.write_text(json.dumps(old))
    (tmp_path / "music.json").write_text(json.dumps(dict(music=dict(beats=[{}] * count))))
    result = agent_cut.look_song("unavailable.wav", tmp_path)
    assert result["energy"] == [dict(start=0, end=5, level=4, beats=count >= 2)]
    assert json.loads(summary.read_text()) == old


def test_old_summary_remains_readable_when_detail_is_damaged(tmp_path):
    summary = dict(energy=[dict(start=0, end=5, level=4, beats=True)])
    (tmp_path / "song.json").write_text(json.dumps(summary))
    (tmp_path / "music.json").write_text("{")
    assert agent_cut.look_song("unavailable.wav", tmp_path) == summary


def test_song_range_keeps_weak_and_coincident_onsets(monkeypatch, tmp_path):
    import clipflow.application.steps as steps

    music = _hits_music()
    music.onsets[4].time = 2.0
    music.onsets[5].time = 2.731234
    (tmp_path / "song.json").write_text(json.dumps(dict(duration=20.0, music="music.json")))
    monkeypatch.setattr(steps, "load_music", lambda path, audio: music)
    monkeypatch.setattr(agent_cut, "_song_activity", lambda *args: {})
    music.bpm = 83.354334
    music.onsets[5].strength = 0.127848
    assert agent_cut.look_song("a.mp3", tmp_path, 2, 3) == dict(
        range=[2.0, 3.0], activity={}, bpm=83.354, columns=["time", "onset_strength", "accent_score"],
        beats=[[2.0, 1.0, 0.14], [2.5, 1.0, 0.15]],
        onsets=[[2.0, 1.0, 0.9], [2.73123, 0.128, 0.05]],
    )
    assert agent_cut.song_events(music, 2.73123, 2.731233)["onsets"] == []
    assert music.onsets[5].time == 2.731234


def test_look_song_zooms_into_a_short_range_only(monkeypatch, tmp_path):
    import clipflow.application.steps as steps

    (tmp_path / "song.json").write_text(json.dumps(dict(duration=20.0, music=str(tmp_path / "music.json"))))
    monkeypatch.setattr(steps, "load_music", lambda path, audio: _hits_music())
    monkeypatch.setattr(agent_cut, "_song_activity", lambda *args: {})
    assert agent_cut.look_song("a.mp3", tmp_path, 2, 4)["range"] == [2.0, 4.0]
    for start, end in [(0, 31), (5, 5), (15, 21)]:
        with pytest.raises(ValueError, match="at most 30 s"):
            agent_cut.look_song("a.mp3", tmp_path, start, end)
    with pytest.raises(ValueError, match="both start and end"):
        agent_cut.look_song("a.mp3", tmp_path, 2)


def test_try_cut_gives_each_use_of_a_repeated_shot_its_own_need(monkeypatch, tmp_path):
    import clipflow.catalog as catalog

    snapshot = dict(shots=[shot("aaaaaaaa1", 0.0, 10.0)])
    clips = [dict(asset_path="v.mp4", source_start=0.5, source_end=2.5, timeline_start=0.0, timeline_end=2.0),
             dict(asset_path="v.mp4", source_start=5.5, source_end=7.5, timeline_start=2.0, timeline_end=4.0)]

    def free_edit(video, shots, audio, output, **kwargs):
        plan = output.with_suffix(".edit_plan.json")
        plan.write_text(json.dumps(dict(clips=clips)))
        return dict(plan=str(plan))

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return snapshot

    monkeypatch.setattr("clipflow.application.steps.free_edit", free_edit)
    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "load_transcript", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda spans: [])
    chapter = dict(brief="Rival", story="look, then strike", needs=["the look", "the strike"], source=[0.0, 60.0])
    result = agent_cut.try_cut("v.mp4", ["aaaaaaaa", "aaaaaaaa"], "a.mp3", tmp_path / "cut.mp4", music_start=0,
                               duration=4, catalog=tmp_path / "c.sqlite3", chapter=chapter, needs=[0, 1],
                               trims=[[0.0, 3.0], [5.0, 8.0]])
    assert [c["need"] for c in result["clips"]] == ["the look", "the strike"]
    assert json.loads((tmp_path / "cut.chapter.json").read_text(encoding="utf-8"))["clip_needs"] == [0, 1]


def test_look_source_names_skipped_runs_and_pages_through_them(monkeypatch, tmp_path):
    import clipflow.catalog as catalog

    many = dict(shots=[shot(f"s{i:011d}", float(i), i + 1.0) for i in range(60)])

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return many

    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "frame_sheets", lambda spans: [])
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda spans: [])
    whole = agent_cut.look_source("v.mp4", 0, 60, catalog=tmp_path / "c.sqlite3")
    assert whole["thinned"] and whole["pages"] == 2 and whole["page"] is None
    assert sum(g["shots"] for g in whole["skipped"]) == 12
    shown = {s["start"] for s in whole["shots"]}
    assert all(g["start"] not in shown and g["end"] - 1 not in shown for g in whole["skipped"])
    second = agent_cut.look_source("v.mp4", 0, 60, catalog=tmp_path / "c.sqlite3", page=1)
    assert not second["thinned"] and second["skipped"] == [] and [s["start"] for s in second["shots"]] == [
        float(i) for i in range(48, 60)]
    with pytest.raises(ValueError, match="page must be 0-1"):
        agent_cut.look_source("v.mp4", 0, 60, catalog=tmp_path / "c.sqlite3", page=2)


def test_inner_cuts_find_hard_changes_and_count_a_quick_transition_once(tmp_path):
    import cv2
    import numpy as np

    from clipflow.scenes import find_inner_cuts

    path = tmp_path / "cuts.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 90))
    colors = [(0, 0, 0)] * 10 + [(255, 255, 255)] * 10 + [(0, 0, 255)] + [(0, 255, 0)] * 9
    for color in colors:
        writer.write(np.full((90, 160, 3), color, np.uint8))
    writer.release()
    assert find_inner_cuts(str(path), 0.0, 3.0) == [1.0, 2.0]
    # The range's own edges are the shot's cuts, not inner ones.
    assert find_inner_cuts(str(path), 1.0, 2.0) == []


def test_infeasible_diagnosis_asks_to_widen_the_shortest_clips():
    from clipflow.planning.sequence_timing import infeasible_diagnosis

    message = infeasible_diagnosis([k / 2 for k in range(13)], [1.0, 0.6, 1.0, 0.7], 0.5)
    assert message.startswith("the shots fill")
    assert "widen the trims of the shortest clips first (clip 1: 0.60 s, clip 3: 0.70 s)" in message
    assert "widen" not in infeasible_diagnosis([0.0, 2.0, 4.0, 6.0], [2.0, 2.0], 0.5)


@pytest.mark.parametrize("holds, duration, expected", [
    (None, 20.0, None),
    ([None, None], 20.0, None),
    ([3.2, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.9], 20.0,
     "holds ask for 27.1 s but this chapter has 20.0 s; take out 7.1 s: drop about 4 clips"),
    ([10.0, 11.0], 20.0, None),  # within 10%: scaled quietly
    ([5.0, None], 20.0, None),  # the free shot takes the rest
    ([5.0, 5.0], 20.0, "holds ask for 10.0 s of 20.0 s; raise them or add a shot"),
])
def test_holds_problem_names_a_budget_the_chapter_cannot_meet(holds, duration, expected):
    problem = agent_cut.holds_problem(holds, duration)
    assert problem == expected if expected is None else problem.startswith(expected)


def test_saved_check_without_indices_retains_the_range_rule(tmp_path):
    (tmp_path / "cut.edit_plan.json").write_text("{}")
    outside = "clip 7 (source 364.8) is outside this chapter's planned range 108-362; follow the plan"
    (tmp_path / "cut.check.json").write_text(json.dumps(dict(problems=[outside, "clip 2 is dark"])))
    (tmp_path / "cut.seen.json").write_text(json.dumps(dict(problems=[])))
    keep = [dict(chapter=0, problem=outside, why="needed"), dict(chapter=0, problem="clip 2 is dark", why="mood")]
    assert agent_cut.unresolved([tmp_path / "cut.edit_plan.json"], keep) == [
        f"chapter 0: {outside} (cannot be kept: widen the chapter's source with plan_song)"]


def test_range_rule_does_not_depend_on_message_wording(tmp_path):
    outside = "clip 2 requires a wider source"
    note = "review quotes: outside this chapter's planned range"
    plan = tmp_path / "cut.edit_plan.json"
    plan.write_text("{}")
    check = dict(problems=[note, outside], range_indices=[1])
    (tmp_path / "cut.check.json").write_text(json.dumps(check))
    (tmp_path / "cut.seen.json").write_text(json.dumps(dict(problems=[note])))
    keep = [dict(problem=p, why="intentional") for p in (outside, note)]
    assert agent_cut.open_cut_problems(plan) == [note, outside, note]
    assert agent_cut.unresolved([plan], keep) == [
        f"chapter 0: {outside} (cannot be kept: widen the chapter's source with plan_song)"]


def test_overrun_notes_name_a_line_heard_over_the_next_clip():
    clips = [timed(0, 2.3, 42.5, 44.8), timed(2.3, 6, 53, 56.7), timed(6, 8, 60, 62)]
    long_line = dict(line=0, at_clip=0, at=0.0, duration=4.0)
    short_line = dict(line=1, at_clip=1, at=3.0, duration=3.5)
    assert agent_cut.overrun_notes(clips, [long_line, short_line], [(41.9, 46.6), None, None]) == [
        "line 0 runs 1.7 s past clip 0 into clip 1; hold clip 0 longer (its shot has 4.7 s), or make sure "
        "clip 1 shows the speaker"]


def _moment_snapshot():
    return {"shots": [{"shot_id": f"shot0000{i}xyz", "candidate": dict(source_start=10.0 * i, source_end=10.0 * i + 10)}
                      for i in range(6)]}


def test_moment_findings_take_only_shots_the_agent_looked_at():
    snap = _moment_snapshot()
    chapter = dict(music_start=0.0, duration=20.0, source=[0.0, 30.0], story="", moments=[
        dict(shot="shot00000", saw="medium: Gin full height, sword in hand", role="he meets the kid", hit=5.0,
             over=[dict(shot="shot00001", saw="his back")]),
        dict(shot="shot00002", saw="", role="", over=[])])
    looked = dict(shots=["shot00000xyz"], ranges=[[9.0, 16.0]])
    problems, todo, notes = agent_cut.moment_findings(0, chapter, snap, looked, [
        dict(time=5.1, strength=9), dict(time=12.0, strength=8), dict(time=14.0, strength=3)])
    assert problems == [
        "chapter 0 moment 1: look_shot shot00002 first, then write what you saw in it",
        "chapter 0 moment 1: write saw: who is in frame, close/medium/wide, a face or a back, in its first and "
        "last frame",
        "chapter 0 moment 1: write role: what this moment does in the story",
        "chapter 0: write its story from your moments: what happens in this part of the edit"]
    assert todo == []
    assert notes == [
        "chapter 0 moment 1: compare shot00002 with one more shot of the same idea and add it to over",
        "chapter 0: strong hits with no moment: 12.00 (8); hit=<time> marks intent only. "
        "In try_cut, use cut_times for a cut or events for a source action"]


@pytest.mark.parametrize("count", [0, 1, 2, 3, 16, 17, 64, 65])
def test_moment_count_uses_the_timeline_capacity(count):
    from clipflow.application.steps import MAX_FREE_SHOTS

    ids = [f"shot{i:08d}" for i in range(count)]
    snapshot = dict(shots=[shot(s, 2 * i, 2 * i + 2) for i, s in enumerate(ids)])
    chapter = dict(music_start=0, duration=max(1, count), source=[0, 140], story="Colors",
                   moments=[dict(shot=s, saw="wide field", role="show color", over=[]) for s in ids])
    problems, todo, _ = agent_cut.moment_findings(0, chapter, snapshot, dict(shots=ids), [])
    if count > MAX_FREE_SHOTS:
        assert problems == [f"chapter 0: {count} moments; keep at most {MAX_FREE_SHOTS}"]
    else:
        assert problems == []
    assert bool(todo) == (count == 0)


@pytest.mark.parametrize("speed", [True, 0, -1, float("inf"), "2"])
def test_invalid_moment_speed_is_rejected(speed):
    with pytest.raises(ValueError, match="speed"):
        agent_cut.normalize_moment(dict(speed=speed))


@pytest.mark.parametrize("minimum", [True, 0, -1, 0.01, float("inf"), float("nan"), "0.2"])
def test_chapter_minimum_rejects_invalid_or_subframe_values(minimum):
    from clipflow.planning.sequence_timing import cut_min_hold

    with pytest.raises(ValueError, match="min_hold"):
        cut_min_hold(minimum)


def test_chapter_minimum_applies_to_trim_capacity_and_unspecified_holds():
    moment = agent_cut.normalize_moment(dict(shot="shot00000", saw="wide sky", role="flash", trim=[0, 0.3]))
    chapter = dict(music_start=0, duration=0.2, source=[0, 1], story="flash", moments=[moment])
    errors, _, _ = agent_cut.moment_findings(0, chapter, _moment_snapshot(), None, [])
    assert errors and "0.5 s" in errors[0]
    for minimum, fits in [(0.2, True), (0.29, False)]:
        plan = dict(chapter, min_hold=minimum)
        issues, todo, _ = agent_cut.moment_findings(0, plan, _moment_snapshot(), None, [])
        assert (not issues and not todo) is fits
    assert agent_cut.holds_problem([0.3, None], 0.5)
    assert agent_cut.holds_problem([0.3, None], 0.5, 0.2) is None


def test_plan_measures_retimed_moments_in_playback_seconds():
    shot = dict(shot="shot00000", saw="wide sky", role="opening", trim=[0, 2.5])
    chapter = dict(music_start=0, duration=4, source=[0, 2.5], story="opening")
    for rate, short in [(0.5, False), (2, True)]:
        moment = agent_cut.normalize_moment(dict(shot, speed=rate))
        plan = dict(chapter, moments=[moment])
        assert agent_cut.plan_problems([plan], 4, _moment_snapshot()) == []
        issues, todo, _ = agent_cut.moment_findings(0, plan, _moment_snapshot(), None, [])
        assert not issues and bool(todo) == short


def test_moment_findings_keep_a_short_plan_a_draft_and_then_ask_its_story():
    snap = _moment_snapshot()
    seen = lambda sid: dict(shot=sid, saw="close: a face", role="a look", over=[dict(shot="shot00005", saw="x")])
    chapter = dict(music_start=0.0, duration=25.0, source=[0.0, 60.0], story="",
                   moments=[seen("shot00000"), seen("shot00001"), dict(seen("shot00002"), trim=[20.0, 22.0])])
    _, todo, _ = agent_cut.moment_findings(0, chapter, snap, None, [])
    assert todo == ["chapter 0: your moments' shots hold 22.0 s for 25.0 s of music; look_shot more of 0-60 s "
                    "and add moments"]
    full = dict(chapter, moments=chapter["moments"] + [seen("shot00003")])
    problems, todo, _ = agent_cut.moment_findings(0, full, snap, None, [])
    assert todo == [] and problems == ["chapter 0: write its story from your moments: what happens in this part "
                                       "of the edit"]


def test_plan_song_adds_moments_to_the_saved_plan_and_refuses_needs_written_blind(monkeypatch):
    import clipflow.catalog as catalog

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return _moment_snapshot()

    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)

    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    song = dict(chapters=[dict(music_start=0.0, duration=20.0)])
    frame = dict(music_start=0.0, duration=20.0, source=[0.0, 30.0])
    blind = agent_cut.plan_song("v.mp4", [dict(frame, needs=["a face", "a knife", "a fall"])], catalog="c",
                                song=song, brief="Rival", why="x")
    assert blind["status"] == "problems" and blind["problems"][0].startswith(
        "chapter 0: needs written before looking are not taken")
    one = dict(shot="shot00000", saw="close: a face", role="a look", line=[3, 4])
    draft = agent_cut.plan_song("v.mp4", [dict(frame, moments=[one], min_hold=0.2)], catalog="c", song=song, brief="Rival", why="x")
    assert draft["status"] == "draft" and draft["chapters"][0]["moments"][0]["line"] == [3, 4]
    more = [dict(one, shot="shot00001", line=7), dict(one, shot="shot00002")]
    done = agent_cut.plan_song("v.mp4", [dict(frame, add=more, story="a look, then a fall")], catalog="c", song=song,
                               brief="Rival", why="x", saved=draft["chapters"], looked=dict(shots=["shot0000"]))
    assert done["status"] == "ok" and [m["shot"] for m in done["chapters"][0]["moments"]] == [
        "shot00000", "shot00001", "shot00002"]
    assert done["chapters"][0]["moments"][1]["line"] == [7, 7]
    assert done["chapters"][0]["min_hold"] == 0.2
    for update in (dict(min_hold=None), dict(moments=more)):
        reset = agent_cut.plan_song("v.mp4", [dict(frame, **update)], catalog="c", song=song,
                                    brief="Rival", saved=done["chapters"])
        assert "min_hold" not in reset["chapters"][0]
    wide = dict(frame, source=[0, 60], moments=[one, *more], story="a look, then a fall")
    for moments in (wide["moments"], wide["moments"][::-1]):
        result = agent_cut.plan_song("v.mp4", [dict(wide, moments=moments)], catalog="c",
                                     song=song, brief="Rival", looked=dict(shots=["shot0000"]))
        assert result["status"] == "ok" and result["todo"] == []


@pytest.mark.parametrize("with_event", [False, True])
def test_try_cut_cuts_the_planned_moments_when_shots_are_left_out(monkeypatch, tmp_path, with_event):
    import clipflow.catalog as catalog

    snapshot = dict(shots=[shot("aaaaaaaa1", 0.0, 4.0), shot("bbbbbbbb2", 4.0, 8.0)])
    clips = [dict(asset_path="v.mp4", source_start=0.5, source_end=3.5, timeline_start=0.0, timeline_end=3.0),
             dict(asset_path="v.mp4", source_start=4.5, source_end=6.5, timeline_start=3.0, timeline_end=5.0)]
    made = {}

    def free_edit(video, shots, audio, output, **kwargs):
        made.update(kwargs, shots=shots)
        plan = output.with_suffix(".edit_plan.json")
        plan.write_text(json.dumps(dict(clips=clips, music_start=0)))
        timing = output.with_suffix(".timing.json")
        timing.write_text(json.dumps(dict(timing=dict(fps=30), safe_spans={"0": [[0, 4]]})))
        return dict(plan=str(plan), timing=str(timing))

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return snapshot

    monkeypatch.setattr("clipflow.application.steps.free_edit", free_edit)
    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "load_transcript", lambda database, source_id: None)
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda spans: [])
    moments = [dict(shot="aaaaaaaa", saw="close: Gin smiles", role="a smile"),
               dict(shot="bbbbbbbb", saw="wide: a roof", role="the roof", trim=[4.5, 6.5])]
    chapter = dict(brief="Gin", story="a smile", min_hold=0.2, needs=["a smile", "the roof"], moments=moments, source=[0.0, 60.0])
    result = agent_cut.try_cut("v.mp4", None, "a.mp3", tmp_path / "cut.mp4", music_start=0, duration=5,
                               catalog=tmp_path / "c.sqlite3", chapter=chapter, looked=dict(shots=["aaaaaaaa1"]),
                               events=[dict(clip=0, source_event=1.75, target_beat=1)] if with_event else None)
    first = result["clips"][0]
    if with_event:
        assert first["event"]["preview_frame"] == 30
        assert first["source"] == [0.75, 3.75]
        assert json.loads((tmp_path / "cut.edit_plan.json").read_text())["clips"][0]["source_start"] == 0.75
    else:
        assert "event" not in first and first["source"] == [0.5, 3.5]
    assert made["min_hold"] == 0.2
    assert made["shots"] == ["aaaaaaaa", "bbbbbbbb"] and made["trims"] == [None, [4.5, 6.5]]
    assert [c["saw"] for c in result["clips"]] == ["close: Gin smiles", "wide: a roof"]
    assert "clip 1: you did not look_shot this shot; look at it before you keep it" in result["notes"]
    moments[1]["speed"] = 0.5
    for tag, options, expected in [
        ("inherit", {}, [1.0, 0.5]),
        ("override", dict(speeds=[None, 1.0]), [1.0, 1.0]),
        ("clear", dict(retiming=[]), [1.0, 1.0]),
        ("replace", dict(retiming=[dict(clip=0, speed=0.8)]), [0.8, 1.0]),
    ]:
        agent_cut.try_cut("v.mp4", None, "a.mp3", tmp_path / f"{tag}.mp4", music_start=0, duration=5,
                          catalog=tmp_path / "c.sqlite3", chapter=chapter, **options)
        assert made["speeds"] == expected
    draft = agent_cut.try_cut("v.mp4", None, "a.mp3", tmp_path / "d.mp4", music_start=0, duration=5,
                              catalog=tmp_path / "c.sqlite3", chapter=dict(chapter, plan_status="draft"))
    assert draft["problems"][0].startswith("the plan is a draft")


def test_jobs_look_shot_remembers_what_the_agent_saw(monkeypatch, tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    monkeypatch.setattr(agent_cut, "look_shot", lambda video, **k: dict(
        shot=k["shot"], range=[1.0, 2.0] if k["shot"] else [k["start"], k["end"]], cuts=[], sheets=[b"sheet"]))
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    jobs.look_shot("v.mp4", shot="abcdefgh1234")
    jobs.look_shot("v.mp4", start=5.0, end=9.0)
    jobs.look_shot("v.mp4", shot="abcdefgh1234")
    jobs.look_shot("v.mp4", start=5.0, end=9.0)
    assert jobs._looked(tmp_path / "v.mp4") == dict(shots=["abcdefgh1234"], ranges=[[5.0, 9.0]])


def test_review_history_is_tied_to_the_video_revision(monkeypatch, tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    source = tmp_path / "v.mp4"
    source.write_bytes(b"old")
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    result = dict(shot=None, range=[0, 1], cuts=[], sheets=[b"sheet"])
    monkeypatch.setattr(agent_cut, "look_shot", lambda *args, **kwargs: result)
    jobs.look_shot("v.mp4", start=0, end=1)
    assert EditJobs(Workspace(tmp_path), operations=object())._looked(source)["ranges"] == [[0, 1]]
    source.write_bytes(b"new")
    assert jobs._looked(source) == dict(shots=[], ranges=[])
    result["sheets"] = []
    jobs.look_shot("v.mp4", start=0, end=1)
    assert jobs._looked(source)["ranges"] == []

    def replace(video, **kwargs):
        video.write_bytes(b"changed during sampling")
        return dict(result, sheets=[b"sheet"])

    monkeypatch.setattr(agent_cut, "look_shot", replace)
    with pytest.raises(ValueError, match="Source changed"):
        jobs.look_shot("v.mp4", start=0, end=1)
    assert jobs._looked(source)["ranges"] == []


def _check_plan(tmp_path, final=False):
    plan = tmp_path / "cut.edit_plan.json"
    plan.write_text(json.dumps(dict(clips=[
        dict(asset_path="v.mp4", source_start=0.0, source_end=2.0, timeline_start=0.0, timeline_end=2.0),
        dict(asset_path="v.mp4", source_start=5.0, source_end=7.0, timeline_start=2.0, timeline_end=4.0)])))
    (tmp_path / "cut.chapter.json").write_text(json.dumps(dict(
        brief="Gin", story="a smile", needs=["a smile", "he leaves"], clip_needs=[0, 1], final=final,
        saws=["close: Gin smiles at the camera", "wide: Gin walks off the roof"])))
    (tmp_path / "cut.voices.json").write_text(json.dumps(dict(voices=[dict(line=3, at=2.1, duration=1.5)])))
    return plan


def test_check_cut_shows_one_clip_at_a_time_and_takes_answers_in_turn(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_cut, "clip_sheet", lambda clip, k: [f"clip {k}".encode()])
    plan = _check_plan(tmp_path)
    early = agent_cut.check_cut(plan, dict(first="a face", last="a face", fits="yes"))
    assert early["status"] == "look" and early["clip"] == 0 and early["problems"] == [
        "answer the clip check_cut shows: start with only the plan"]
    first = agent_cut.check_cut(plan)
    assert first["clip"] == 0 and first["sheets"] == [b"clip 0"] and first["planned"] == "close: Gin smiles at the camera"
    assert "Line" not in first["ask"] and "fits" in first["ask"]
    assert "try_cut" in first["picture_review"]["timing"]
    again = agent_cut.check_cut(plan)
    assert again["clip"] == 0
    blank = agent_cut.check_cut(plan, dict(first="", last="x", fits="yes"))
    assert blank["clip"] == 0 and blank["problems"] == ["clip 0: write what its first and its last frame show"]
    no_bad = agent_cut.check_cut(plan, dict(first="close: Gin smiles", last="close: Gin smiles", fits="yes"))
    assert no_bad["clip"] == 0 and no_bad["problems"][0].startswith("clip 0: write bad:")
    second = agent_cut.check_cut(plan, dict(first="close: Gin smiles", last="close: Gin smiles", fits="yes",
                                            speech="none", bad="none"))
    assert second["clip"] == 1 and second["line"] == 3 and "Line 3 plays over it" in second["ask"]
    assert "speech sync" in second["picture_review"]["timing"]
    no_fit = agent_cut.check_cut(plan, dict(first="a ceiling", last="a tiny figure", speech="none", bad="none"))
    assert no_fit["clip"] == 1 and no_fit["problems"][0].startswith('clip 1: say whether it shows its need "he leaves"')
    done = agent_cut.check_cut(plan, dict(first="a ceiling and sky", last="a tiny figure far below", fits="no",
                                          speech="none", bad="none", isolation={"3": "clean"}))
    assert done["status"] == "problems" and done["problems"] == [
        'clip 1 should show "he leaves" but shows a ceiling and sky ... a tiny figure far below; pick a shot that '
        "does, or change the plan with plan_song"]
    saved = json.loads((tmp_path / "cut.seen.json").read_text(encoding="utf-8"))
    assert [s["first"] for s in saved["seen"]] == ["close: Gin smiles", "a ceiling and sky"]
    assert agent_cut.open_cut_problems(plan) == done["problems"]


def test_check_cut_names_a_wrong_ending(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_cut, "clip_sheet", lambda clip, k: [])
    plan = _check_plan(tmp_path, final=True)
    agent_cut.check_cut(plan)
    agent_cut.check_cut(plan, dict(first="a smile", last="a smile", fits="yes", speech="none", bad="None."))
    done = agent_cut.check_cut(plan, dict(first="a white flash", last="a white flash", fits="partly",
                                          speech="none", bad="the whole clip is a white flash", isolation={"3": "clean"}))
    assert done["problems"][0].startswith('clip 1 ends the edit and should show "he leaves"')
    assert done["problems"][1:] == ["clip 1 has a bad frame: the whole clip is a white flash; trim it off or pick "
                                    "another shot"] and "next" not in done


def test_check_cut_ok_says_to_render_and_look_final(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_cut, "clip_sheet", lambda clip, k: [])
    plan = _check_plan(tmp_path)
    agent_cut.check_cut(plan)
    agent_cut.check_cut(plan, dict(first="a smile", last="a smile", fits="yes", speech="none", bad="none"))
    done = agent_cut.check_cut(plan, dict(first="he walks off", last="he walks off", fits="yes", speech="none",
                                          bad="none", isolation={"3": "clean"}))
    assert done["status"] == "ok" and done["next"].startswith("apply_cut this plan") and "look_final" in done["next"]


def test_clip_sheet_shows_one_labelled_row(monkeypatch):
    import clipflow.scenes as scenes

    calls = []
    monkeypatch.setattr(scenes, "create_timed_frame_sheets",
                        lambda path, times, **kw: calls.append((path, times, kw)) or [b"s"])
    assert agent_cut.clip_sheet(dict(asset_path="v.mp4", source_start=4.0, source_end=5.0), 4) == [b"s"]
    path, times, kw = calls[0]
    assert path == "v.mp4" and times == [4.05, 4.5, 4.95] and kw["columns"] == 3
    assert kw["labels"] == ["clip 4 START", "clip 4 MIDDLE", "clip 4 END"]


def test_single_shot_review_samples_preview_when_there_are_no_cuts_or_lines():
    plan = dict(clips=[dict(timeline_start=42.0, timeline_end=44.0)])
    assert agent_cut.final_marks(plan) == [(0.0, "start"), (0.975, "middle"), (1.95, "end")]
    plan["dialogue_overlays"] = [dict(timeline_start=42.0)]
    assert agent_cut.final_marks(plan) == [(agent_cut.FINAL_LOOK_SECONDS, "line 0 starts")]


def test_look_final_shows_cuts_and_line_starts_and_records_the_answer(monkeypatch, tmp_path):
    import clipflow.scenes as scenes

    final = tmp_path / "cut.final.edit_plan.json"
    final.write_text(json.dumps(dict(
        clips=[dict(timeline_start=229.76, timeline_end=232.0), dict(timeline_start=232.0, timeline_end=235.0),
               dict(timeline_start=235.0, timeline_end=239.76)],
        dialogue_overlays=[dict(timeline_start=231.0)])))
    shown = {}
    monkeypatch.setattr(scenes, "create_timed_frame_sheets",
                        lambda video, times, **kw: shown.update(times=times, labels=kw["labels"]) or [b"s"])
    look = agent_cut.look_final(final, tmp_path / "cut.final.mp4")
    assert look["status"] == "look" and look["sheets"] == [b"s"]
    assert shown["labels"] == ["line 0 starts", "cut 0|1 before", "cut 0|1 after", "cut 1|2 before", "cut 1|2 after"]
    assert [round(t, 2) for t in shown["times"]] == [1.54, 1.94, 2.54, 4.94, 5.54]
    kept = agent_cut.look_final(final, tmp_path / "cut.final.mp4", dict(lines="Gin smiles", worst="cut 1|2", redo=False, speech=["none"] * 3))
    assert kept["status"] == "answer" and kept["problems"] == [
        "you named cut 1|2 as the worst: fix it (redo: true), or say in keep why it stays"]
    done = agent_cut.look_final(final, tmp_path / "cut.final.mp4", dict(lines="Gin smiles", worst="cut 1|2", redo=True))
    assert done["status"] == "done" and done["next"].startswith("change the moments")
    assert json.loads((tmp_path / "cut.final.look.json").read_text(encoding="utf-8"))["answer"]["worst"] == "cut 1|2"


def test_jobs_look_final_waits_for_the_render(monkeypatch, tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    run = tmp_path / "output" / "cut-1"
    run.mkdir(parents=True)
    plan = run / "cut.edit_plan.json"
    plan.write_text("{}")
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    with pytest.raises(ValueError, match="apply_cut has not finished"):
        jobs.look_final(plan=str(plan))
    saved = jobs._cut_result_file([plan])
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps(dict(state="done", plan=str(run / "cut.final.edit_plan.json"),
                                     preview=str(run / "cut.final.mp4"))))
    with pytest.raises(ValueError, match="apply_cut has not finished"):
        jobs.look_final(plan=str(plan))
    (run / "cut.seen.json").write_text('{"problems":[]}')
    monkeypatch.setattr(agent_cut, "apply_cut", lambda path, **kw: _render_fixture(kw["output_dir"]))
    assert _wait_for_cut(jobs, plan)["state"] == "done"
    monkeypatch.setattr(agent_cut, "look_final", lambda final, video, answer: dict(status="look", final=str(final),
                                                                                   video=str(video), sheets=[]))
    result = jobs.look_final(plan=str(plan))
    assert result["final"].endswith("cut.final.edit_plan.json") and result["video"].endswith("cut.final.mp4")


def test_scene_notes_name_a_line_over_a_shot_from_another_scene():
    voices = [dict(line=0, at_clip=0, source_start=74.6, source_end=76.1),
              dict(line=1, at_clip=1, source_start=42.5, source_end=44.0)]
    assert agent_cut.scene_notes(voices, [(134.7, 144.6), (35.4, 38.5)]) == [
        "line 0 (source 74.6) plays over clip 0, a shot from 134.7 s, another scene: its lips will not match; "
        "check on the sheet that no other character talks there and no mouth moves to other words"]


def test_story_notes_are_advisory_and_respect_intentional_jumps():
    snap = _moment_snapshot()
    m = lambda sid, saw, **kw: dict(shot=sid, saw=saw, role="r", **kw)
    chapter = dict(source=[0.0, 60.0], moments=[m("shot00002", "close: a smile"), m("shot00000", "close: eyes"),
                                                m("shot00003", "close: a grin", line=[1, 1]),
                                                m("shot00004", "Close: him again")])
    notes = agent_cut.story_notes(0, chapter, snap, [(20.0, 30.0)])
    assert notes == [
        "chapter 0 moment 0: someone talks in this shot (100%) and it has no line; give it its line, or check on its "
        "frames that no mouth moves",
        "chapter 0 moment 1: source order goes back from 20 to 0 s",
        "chapter 0: 4 of 4 moments are close; a wide or an action shot would give them room"]
    assert agent_cut.story_notes(0, dict(chapter, flashback=True), snap, None) == notes[-1:]
    chapter["moments"][1]["jump"] = "he remembers"
    assert agent_cut.story_notes(0, chapter, snap, None) == notes[-1:]
    calm = dict(source=[0.0, 20.0], moments=[m("shot00000", "wide: a roof"), m("shot00001", "close: a face")])
    assert agent_cut.story_notes(0, calm, snap, None) == []


def test_look_shot_shows_speech_and_the_lines_spoken_in_the_shot(monkeypatch, tmp_path):
    import types

    import clipflow.scenes as scenes

    _one_shot_catalog(monkeypatch)
    seg = lambda text, a, b: types.SimpleNamespace(text=text, start=a, end=b, words=[])
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: [(4.5, 5.5)])
    monkeypatch.setattr(agent_cut, "load_transcript", lambda database, source_id: types.SimpleNamespace(
        segments=[seg("Bye-bye now.", 4.6, 5.4), seg("Later.", 9.0, 10.0)]))
    monkeypatch.setattr(scenes, "create_timed_frame_sheets", lambda path, times, **kw: [])
    monkeypatch.setattr(scenes, "find_inner_cuts", lambda path, start, end: [])
    result = agent_cut.look_shot("v.mp4", catalog=tmp_path / "c.sqlite3", shot="abcdef01")
    assert result["speech"] == 0.49 and result["lines"] == [dict(line=0, text="Bye-bye now.")]


def test_jump_is_kept_on_moments_and_chapters():
    assert agent_cut.normalize_moment(dict(shot="a", saw="s", role="r", jump=" he remembers "))["jump"] == "he remembers"
    assert "jump" not in agent_cut.normalize_moment(dict(shot="a", saw="s", role="r", jump="  "))


def test_a_voice_starting_early_over_a_talking_clip_is_a_problem_and_named():
    clips = [dict(source_start=134.7, source_end=139.45, timeline_start=2.35, timeline_end=7.09),
             dict(source_start=75.25, source_end=78.59, timeline_start=7.09, timeline_end=10.43)]
    voice = dict(line=1, at_clip=1, at=6.46, duration=1.48, source_start=74.62, source_end=76.1)
    speech = [(138.0, 139.4)]  # the night shot talks only at its end, under the early voice
    problems, _ = agent_cut.cut_findings(clips, speech, [voice])
    assert problems == ["clip 0 shows another mouth talking (94%) while line 1 plays over it (6.5-7.1 s); pick a "
                        "quiet shot or move the line"]
    assert agent_cut.scene_notes([voice], [(134.7, 144.6), (75.25, 78.67)]) == [
        "line 1 is spoken at 74.6 s, before clip 1's shot starts (75.2 s): its own shot is the one before, and its "
        "voice may start over the clip before this one"]


def test_jobs_apply_cut_says_what_follows_a_render_state():
    from clipflow.application.mcp.jobs import _with_next

    assert "in ~20 s" in _with_next(dict(state="rendering"))["next"]
    assert _with_next(dict(state="done"))["next"].startswith("look_final")
    assert "next" not in _with_next(dict(state="failed"))


def test_line_offers_follow_clip_order_and_skip_untranscribed_speech():
    clips = [timed(0, 2, 20, 22), timed(2, 4, 0, 2), timed(4, 6, 10, 12)]
    problems, offers = agent_cut.cut_findings(
        clips, [(0, 2), (10, 12), (20, 22)], spoken=[(4, 10, 12), (7, 20, 21), (8, 21, 22)])
    assert len(problems) == 3
    assert offers == [dict(segments=[7, 8], at_clip=0), dict(segments=[4, 4], at_clip=2)]


@pytest.mark.parametrize("rate", [0.5, 1.0, 2.0])
def test_voice_overlap_uses_source_speed_and_reports_timeline_seconds(rate):
    clip = dict(timed(42, 46, 10, 10 + 4 * rate), speed=rate)
    over = dict(at=43, duration=0.5, line=1, source_start=80, source_end=80.5, at_clip=1)
    issues, _ = agent_cut.cut_findings([clip], [(10 + rate, 10 + 1.5 * rate)], [over])
    assert len(issues) == 1 and "while line 1 plays over it (43.0-43.5 s)" in issues[0]
    if rate != 1:
        assert agent_cut.cut_problems([clip], [(11, 11 + 0.5 * rate)], [over]) == []


def test_a_voice_over_part_of_a_clip_leaves_only_its_unvoiced_talk_silent():
    clips = [timed(0, 4, 10, 14)]
    # Another line is heard over the clip's first 2 s, where it talks; its last 2 s are quiet.
    over = dict(line=0, at_clip=1, at=-1.0, duration=3.0, source_start=50.0, source_end=53.0)
    assert agent_cut.cut_findings(clips, [(10.0, 12.0)], [over])[0] == [
        "clip 0 shows another mouth talking (50%) under line 0; pick a quiet shot"]
    # Heard over its quiet end, the clip still talks silently at its start.
    late = dict(over, at=2.0, duration=2.0)
    assert agent_cut.cut_findings(clips, [(10.0, 11.8)], [late])[0][0].startswith(
        "clip 0 talks in the source (45%) and is silent here")


def test_clear_edges_slides_a_clip_off_another_shots_frames(monkeypatch):
    import clipflow.scenes as scenes

    cuts = {"tail": [62.29]}
    monkeypatch.setattr(scenes, "find_inner_cuts",
                        lambda path, start, end, edge=0: [c for c in cuts["tail"] if start <= c <= end])
    clip = dict(asset_path="v.mp4", source_start=57.05, source_end=62.3, timeline_start=5.17, timeline_end=10.43)
    slid, note = agent_cut.clear_edges(clip, (56.63, 62.33), 2, [])
    assert (round(slid["source_start"], 2), round(slid["source_end"], 2)) == (56.94, 62.19)
    assert slid["timeline_end"] == 10.43
    assert note == "clip 2 slid 0.11 s earlier in its shot to leave out another shot's frames at its end"
    stuck, note = agent_cut.clear_edges(clip, (57.05, 62.33), 2, [])
    assert stuck is clip and note.startswith("clip 2 shows another shot's frames at its end (a cut at 62.29 s)")
    cuts["tail"] = []
    assert agent_cut.clear_edges(clip, (56.63, 62.33), 2, []) == (clip, None)


def test_a_line_rings_on_after_its_last_word_but_stops_before_the_next():
    from clipflow.contracts.speech import SpeechAnalysis

    analysis = SpeechAnalysis.model_validate(dict(file_path="s.mp4", duration=100, segments=[
        dict(text="Bye-bye now.", start=74.7, end=75.9, words=[dict(word="Bye-bye", start=74.7, end=75.3, probability=0.9),
                                                             dict(word="now.", start=75.58, end=75.92, probability=0.9)]),
        dict(text="So.", start=76.2, end=76.5, words=[dict(word="So.", start=76.2, end=76.5, probability=0.9)]),
        dict(text="Later.", start=90.0, end=91.0, words=[dict(word="Later.", start=90.0, end=91.0, probability=0.9)])]))
    near, far = agent_cut.line_spans(analysis, [dict(segments=[0, 0], at_clip=0), dict(segments=[2, 2], at_clip=1)])
    assert round(near["source_end"], 2) == 76.15  # 0.05 s before "So."
    assert round(far["source_end"], 2) == 91.5  # 0.5 s of tail


def test_muted_spans_find_digital_silence_but_not_short_pauses(tmp_path):
    import subprocess

    clip = tmp_path / "half_muted.wav"
    # 2 s of tone, a 1 s pause, 1 s of tone, then 3 s of nothing.
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=7",
                    "-af", "volume=enable='between(t,2,3)+gte(t,4)':volume=0", str(clip)], check=True)
    [(a, b)] = agent_cut.muted_spans(clip)
    assert abs(a - 4.0) <= 0.15 and abs(b - 7.0) <= 0.15
    assert agent_cut.muted_spans(tmp_path / "missing.mp4") == []


@pytest.mark.parametrize("silent_first", [False, True])
def test_muted_spans_use_first_audio_stream(tmp_path, silent_first):
    import subprocess

    clip = tmp_path / "tracks.mka"
    sources = [
        "anoisesrc=r=8000:d=3:seed=42",
        "anullsrc=r=8000:cl=mono:d=3",
    ]
    if silent_first:
        sources.reverse()

    subprocess.run(
        ["ffmpeg", "-v", "error",
         "-f", "lavfi", "-i", sources[0],
         "-f", "lavfi", "-i", sources[1],
         "-map", "0:a", "-map", "1:a",
         "-disposition:a:0", "0",
         "-disposition:a:1", "default",
         "-c:a", "pcm_s16le", str(clip)],
        check=True,
    )

    expected = [(0.0, 3.0)] if silent_first else []
    assert agent_cut.muted_spans(clip) == expected


def test_muted_share_and_text_name_the_silent_part():
    muted = [(115.0, 219.3)]
    assert agent_cut.muted_share(110.0, 120.0, muted) == 0.5
    assert agent_cut.muted_share(10.0, 20.0, muted) == 0.0
    assert agent_cut.muted_text(134.7, 143.5, muted) == "115.0-219.3 s"


def test_video_without_audio_has_a_finite_silent_interval(tmp_path):
    import subprocess

    video = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=1", "-an", str(video)],
                   check=True)
    assert agent_cut.muted_spans(video) == [(0.0, 1.0)]


def test_plan_song_notes_moments_from_a_part_with_no_sound(monkeypatch):
    import clipflow.catalog as catalog

    class Catalog:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_source_analysis(self, source_id, version):
            return _moment_snapshot()

    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(agent_cut, "source_speech", lambda database, source_id: None)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda video: "src")
    monkeypatch.setattr(agent_cut, "muted_spans", lambda video: [(30.0, 60.0)])
    moment = lambda sid, role: dict(shot=sid, saw="close: the rival's face", role=role, over=[])
    first = [moment("shot00000", "Rival close-up"), moment("shot00001", "the knife"), moment("shot00002", "a look")]
    second = [moment("shot00003", "the run"), moment("shot00004", "the fall"), moment("shot00005", "he walks away")]
    song = dict(chapters=[dict(music_start=0.0, duration=20.0), dict(music_start=20.0, duration=20.0)])
    result = agent_cut.plan_song("v.mp4", [dict(story="the ambush", moments=first, music_start=0.0, duration=20.0,
                                                source=[0.0, 30.0]),
                                           dict(story="the escape", moments=second, music_start=20.0, duration=20.0,
                                                source=[30.0, 60.0])],
                                 catalog="c.sqlite3", song=song, brief="Rival")
    assert result["status"] == "ok" and not result["problems"]
    silent = [note for note in result["notes"] if "no sound" in note]
    assert [p.split(":")[0] for p in silent] == [f"chapter 1 moment {i}" for i in range(3)]
    assert "shot00003" in silent[0] and "30.0-60.0 s" in silent[0]


@pytest.mark.parametrize("legacy", [dict(speeds=[1]), dict(ramps=[])])
def test_sparse_and_legacy_are_mutually_exclusive(tmp_path, legacy):
    result = agent_cut.try_cut("v.mp4", ["aaaaaaaa"], "m.mp3", tmp_path / "cut.mp4",
                               catalog=tmp_path / "c", music_start=0, duration=2,
                               chapter=dict(needs=["beat"], source=[0, 4]), needs=[0], retiming=[], **legacy)
    assert result["plan"] is None
    assert "Use retiming alone" in result["problems"][0]
