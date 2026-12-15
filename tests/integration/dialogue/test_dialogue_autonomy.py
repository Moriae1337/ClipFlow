"""Agent Cut speech evidence, independent placement, explicit mix and final review."""

import json
from pathlib import Path

import pytest

from clipflow.application.editing import agent_cut as cut
from clipflow.application.editing import speech_review
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.rendering import voice_levels

pytestmark = pytest.mark.core


@pytest.fixture
def chapter(tmp_path, monkeypatch):
    monkeypatch.setattr(cut, "clip_sheet", lambda *_: [])
    plan = tmp_path / "cut.edit_plan.json"
    clip = dict(asset_path="example.mp4", source_start=4, source_end=6, timeline_start=1, timeline_end=3)
    plan.write_text(json.dumps(dict(clips=[clip], music_start=1)))
    voices = [dict(at=1.2, line=0, source_start=4.2, source_end=5.2, duration=1)]
    cut.cut_artifact(plan, ".voices.json").write_text(json.dumps(dict(voices=voices)))
    return plan


def verdict(plan, speech):
    assert cut.check_cut(plan)["status"] == "look"
    return cut.check_cut(plan, dict(first="face", last="face", bad="none", speech=speech, isolation={"0": "clean"}))


@pytest.mark.parametrize("report", [None, True, {}, {"1": "clean"}, {"0": "unknown"}, {"0": True}, {"0": "noisy"}])
def test_isolation_retry_and_saved_comparison(chapter, report):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    jobs = EditJobs(Workspace(chapter.parent), operations=object())
    try:
        shown = jobs.check_cut(chapter.name)
        assert 'isolation={"0":"clean"}' in shown["ask"]
        answer = dict(first="face", last="face", bad="none", speech="none")
        if report is not None:
            answer["isolation"] = report
        retry = jobs.check_cut(chapter.name, answer)
        assert retry["status"] == "look" and retry["clip"] == 0
        assert "line 0" in retry["problems"][0]
        if report == {"0": "noisy"}:
            assert "compare the original and isolated" in retry["problems"][0]
        assert speech_review.blockers(chapter)
        answer["isolation"] = {"0": "compared"}
        assert jobs.check_cut(chapter.name, answer)["status"] == "ok"
        assert speech_review.read(chapter, ".seen.json")["seen"][0]["isolation"] == {"0": "compared"}
        assert not speech_review.blockers(chapter)
    finally:
        jobs.close()


def test_isolation_checks_each_overlapping_line(chapter):
    path = cut.cut_artifact(chapter, ".voices.json")
    data = json.loads(path.read_bytes())
    data["voices"].extend([dict(at=2.1, duration=.5, line=3), dict(at=3, duration=1, line=7)])
    path.write_text(json.dumps(data))
    cut.check_cut(chapter)
    answer = dict(first="face", last="face", bad="none", speech=[dict(start=1.3, end=2, line=0)],
                  isolation={"0": "clean", "3": "noisy"})
    retry = cut.check_cut(chapter, answer)
    assert len(retry["problems"]) == 1 and "line 3" in retry["problems"][0]
    answer["isolation"]["3"] = "compared"
    assert cut.check_cut(chapter, answer)["status"] == "ok"


@pytest.mark.parametrize("speech", [
    "silent", "wrong_speaker", "desync", "unknown", None, [], True,
    [dict(start=1.1, end=1.5, line=0)], [dict(start=1.3, end=1.6, line=1)],
    [dict(start=1.3, end=2.3, line=0)], [dict(start=1.3, end=1.6, line=False)],
])
def test_nonwaivable(chapter, speech):
    result = verdict(chapter, speech)
    assert result["status"] in ("look", "rejected")
    keep = [dict(problem=m, why="intentional") for m in cut.open_cut_problems(chapter)]
    assert cut.unresolved([chapter], keep)
    with pytest.raises(ValueError, match="speech|review"):
        cut.apply_cut(chapter, catalog=chapter.parent / "catalog")


def test_check_allows_offscreen_and_synced_then_invalidates_revision(chapter):
    for speech in ("none", [dict(start=1.2, end=2.2, line=0)]):
        assert verdict(chapter, speech)["status"] == "ok"
        assert not cut.unresolved([chapter])
    path = cut.cut_artifact(chapter, ".voices.json")
    voice = json.loads(path.read_text())["voices"][0]
    voice["source_start"] += .28
    path.write_text(json.dumps(dict(voices=[voice])))
    assert speech_review.blockers(chapter)
    result = verdict(chapter, [dict(start=1.2, end=2, line=0)])
    assert "280" in result["problems"][0]
    assert verdict(chapter, "none")["status"] == "ok"
    assert not cut.unresolved([chapter])


def test_empty_picture_audio_and_negative_offset(chapter):
    cut.cut_artifact(chapter, ".voices.json").unlink()
    assert verdict(chapter, [dict(start=1.2, end=2, line=0)])["status"] == "rejected"
    assert verdict(chapter, "none")["status"] == "ok"
    clips = [dict(timeline_start=5, timeline_end=6), dict(timeline_start=6, timeline_end=7)]
    analysis = SpeechAnalysis(file_path="v", duration=10, segments=[])
    spans = cut.line_spans(analysis, [dict(source=[.5, 1], at_clip=1, offset=-.25, gain=.6, duck_db=0)])
    picture, voices, issues = cut.place_lines(clips, spans, [None, None])
    assert not issues and picture == clips
    assert voices == [dict(spans[0], at_music=5.75, at=5.75, at_clip=0)]


def test_review_shows_short_lead_in(chapter):
    sidecar = cut.cut_artifact(chapter, ".voices.json")
    sidecar.write_text(json.dumps(dict(voices=[dict(at=.2, duration=1, line=5)])))
    review = cut.check_cut(chapter)
    assert review["line"] == review["voices"][0]["line"] == 5


@pytest.mark.parametrize("speech,allowed", [
    (["none"], True), (["synced"], True), (["silent"], False), (["wrong_speaker"], False),
    (["desync"], False), (["unknown"], False), ([], False), (None, False),
])
def test_final_verdict(chapter, speech, allowed):
    data = json.loads(chapter.read_bytes())
    data.update(dialogue_overlays=[dict(timeline_start=1.2, source_start=0, source_end=1)])
    chapter.write_text(json.dumps(data))
    result = cut.look_final(chapter, "preview.mp4", dict(speech=speech, keep="ok", redo=False))
    assert (result["status"] == "done") == allowed
    assert bool(speech_review.read(chapter, ".look.json").get("accepted")) == allowed
    if allowed:
        flipped = ["none" if speech == ["synced"] else "synced"]
        assert cut.look_final(chapter, "preview.mp4", dict(speech=speech), expected_speech=flipped)["status"] == "rejected"


@pytest.mark.parametrize("params", [
    dict(gain=0), dict(gain=True), dict(duck_db=1), dict(unknown=1), dict(offset=.1),
    dict(source=[0, 2], segments=[0]), dict(source=[0, 8]), dict(padding=[1, 2]),
])
def test_invalid_audio_options(params):
    analysis = SpeechAnalysis(file_path="v", duration=3, segments=[])
    with pytest.raises(ValueError, match="line 0"):
        cut.line_spans(analysis, [dict({"source": [0, 1], "at_music": 2}, **params)])


def test_explicit_mix_survives_quiet_voice(monkeypatch):
    from clipflow.contracts.plan import DialogueOverlay, EditPlan, TimelineClip

    plan = EditPlan(music_path="m", music_end=2, clips=[TimelineClip(
        asset_path="v", source_start=0, source_end=2, timeline_start=0, timeline_end=2)],
        dialogue_overlays=[DialogueOverlay(asset_path="a", source_start=0, source_end=1, timeline_start=0,
                                           gain=.35, music_duck=1)])
    monkeypatch.setattr(voice_levels, "measure_voice_levels", lambda _: [
        dict(voice_db=-40, music_db=-10, voice_band_db=-40, music_band_db=-10)])
    for db in (0, -4, -12):
        mix = voice_levels.fit_voice_mix(plan, db, fixed_gains=[0])
        assert mix["gains"] == [.35] and mix["ducks"] == [voice_levels.duck_gain(db)]


def test_rejection_precedes_saved_render(chapter, monkeypatch):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    jobs = EditJobs(Workspace(chapter.parent), operations=object())
    try:
        monkeypatch.setattr(jobs, "_saved_cut", lambda *_: pytest.fail("must check speech before cache"))
        cut.check_cut(chapter)
        assert cut.check_cut(chapter, dict(speech="wrong_speaker"))["status"] == "rejected"
        result = jobs.apply_cut(plan=chapter.name, keep=[dict(problem="wrong_speaker", why="keep")])
        assert result["state"] == "rejected" and "wrong_speaker" in result["open_problems"][0]
    finally:
        jobs.close()


def test_final_rejection_stops_cache_even_with_overrides(chapter, monkeypatch):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    jobs = EditJobs(Workspace(chapter.parent), operations=object())
    try:
        assert verdict(chapter, [dict(start=1.3, end=2, line=0)])["status"] == "ok"
        final = chapter.with_name("final.edit_plan.json")
        final.write_bytes(chapter.read_bytes())
        saved = dict(state="done", plan=str(final), preview="preview.mp4")
        monkeypatch.setattr(jobs, "_saved_cut", lambda *_: saved)
        answer = dict(speech=["wrong_speaker"], keep="intentional", redo=False)
        assert jobs.look_final(plan=chapter.name, answer=answer)["status"] == "rejected"
        result = jobs.apply_cut(plan=chapter.name, keep=[dict(problem="wrong_speaker", why="keep")])
        assert result["state"] == "rejected"
    finally:
        jobs.close()


def test_stem_must_have_samples_during_visible_speech(chapter):
    import wave
    from types import SimpleNamespace

    assert verdict(chapter, [dict(start=1.2, end=1.8, line=0)])["status"] == "ok"
    path = chapter.with_suffix(".wav")
    overlay = SimpleNamespace(asset_path=str(path), source_start=0, timeline_start=1.2)
    for voiced in (False, True):
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "PCM"))
            wav.writeframes((b"\x01\0" if voiced else b"\0\0") * 4800 + b"\x10\0" * 3200)
        if voiced:
            speech_review.check_stems(chapter, [dict(line=0)], [overlay])
        else:
            with pytest.raises(ValueError, match="silent voice"):
                speech_review.check_stems(chapter, [dict(line=0)], [overlay])


def test_original_and_isolated_excerpts_can_share_an_interval(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from clipflow.application.editing import dialogue_generation, voice_assets

    original, isolated = [], []
    monkeypatch.setattr(voice_assets, "export_moment_audio", lambda *args: original.append(args))

    def separate(options, *_args, **_kwargs):
        isolated.extend(options)
        return dict(stems={o.cue_id: dict(asset_path="voice.wav") for o in options})

    monkeypatch.setattr(dialogue_generation, "isolate_verified_dialogue_stems", separate)
    options = [SimpleNamespace(cue_id=k, source_video_path="v.mp4", source_start=.75, source_end=1.25)
               for k in ("a", "b", "a", "b")]
    assets = voice_assets.prepare_assets(options, [dict(audio="original"), {}] * 2, tmp_path)
    assert len(original) == len(isolated) == 1
    assert assets["a"]["source_end"] == .5 and assets["b"]["asset_path"] == "voice.wav"


def test_mcp_dialogue_revision_is_immutable_and_needs_fresh_review(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.application import steps
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.application.sources import inventory
    from clipflow.interfaces.mcp.tools import create_server

    parent = tmp_path / "original.edit_plan.json"
    video = tmp_path / "v.mp4"
    video.touch()
    clip = dict(asset_path=str(video), source_start=1, source_end=2, speed=.5, timeline_start=3, timeline_end=5)
    raw = json.dumps(dict(clips=[clip], music_start=3, music_end=5, music_path="m.mp3"), indent=2).encode()
    parent.write_bytes(raw)
    seen = cut.cut_artifact(parent, ".seen.json")
    seen.write_bytes(b'{"problems":[]}')
    cut.cut_artifact(parent, ".check.json").write_text(json.dumps(dict(problems=["range"], range_indices=[0])))
    monkeypatch.setattr(inventory, "probe_video", lambda *_: dict(duration_seconds=10))
    monkeypatch.setattr(cut, "muted_spans", lambda *_: [])
    monkeypatch.setattr(steps, "free_edit", lambda *_a, **_kw: pytest.fail("picture solver called"))
    jobs = EditJobs(Workspace(tmp_path))
    monkeypatch.setattr(jobs, "_planned_chapter", lambda *_: pytest.fail("song planning called"))

    async def check():
        server = create_server(jobs)
        paths = set()
        for lines in ([], [dict(source=[.5, 1], at_clip=0, audio="original")]):
            reply = await server.call_tool("revise_dialogue", dict(plan=parent.name, lines=lines, include_words=True))
            blocks = reply[0] if isinstance(reply, tuple) else reply
            result = json.loads(blocks[0].text)
            path = Path(result["plan"])
            assert path != parent and path.read_bytes() == raw
            assert not cut.cut_artifact(path, ".seen.json").exists()
            assert result["problems"] == ["range"] and speech_review.blockers(path)
            assert speech_review.read(path, ".check.json")["range_indices"] == [0]
            assert len(result["voices"]) == len(lines)
            if lines:
                assert result["voices"][0]["at"] == 3
            paths.add(path)
        assert len(paths) == 2 and parent.read_bytes() == raw and seen.read_bytes() == b'{"problems":[]}'
    try:
        anyio.run(check)
    finally:
        jobs.close()
