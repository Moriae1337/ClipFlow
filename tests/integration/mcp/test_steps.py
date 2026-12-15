import json
from pathlib import Path

import pytest

from clipflow.application import steps
from clipflow.application.editing import timing
from clipflow.contracts.music import BeatPoint, MusicAnalysis


def song(duration=60.0):
    beats = [BeatPoint(time=t / 2) for t in range(int(duration * 2))]
    return MusicAnalysis(file_path="a.mp3", duration=duration, bpm=120, beats=beats, onsets=beats[::2],
                         best_start=0.0, best_end=15.0)


@pytest.fixture
def audio(tmp_path, monkeypatch):
    calls = []

    def analyze(path, target_window):
        calls.append(path)
        return type("Prepared", (), {"music": song()})()

    monkeypatch.setattr(timing, "analyze_music_with_activity", analyze)
    path = tmp_path / "a.mp3"
    path.write_bytes(b"song")
    return path, calls


def test_music_file_round_trips_for_its_song(audio, tmp_path):
    path, _ = audio
    written = steps.analyze_music_file(path, tmp_path / "music.json")
    assert json.loads(written.read_text(encoding="utf-8"))["kind"] == "music"
    assert steps.load_music(written, path) == song()
    with pytest.raises(FileExistsError):
        steps.analyze_music_file(path, written)


def test_music_file_rejects_another_song_or_another_kind(audio, tmp_path):
    path, _ = audio
    written = steps.analyze_music_file(path, tmp_path / "music.json")
    other = tmp_path / "b.mp3"
    other.write_bytes(b"other song")
    with pytest.raises(ValueError, match="different song"):
        steps.load_music(written, other)
    block_map = tmp_path / "block_map.json"
    block_map.write_text(json.dumps(dict(format=1, blocks=[])), encoding="utf-8")
    with pytest.raises(ValueError, match="not a music.json"):
        steps.load_music(block_map, path)


def test_mcp_reports_locked_cuts_on_the_chapter_clock(cut_window, tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import anyio
    from clipflow.application.editing import agent_cut
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    video, audio, snapshot, _ = cut_window
    jobs = EditJobs(Workspace(tmp_path))
    chapter = dict(needs=["one", "two", "three"], source=[0, 25], story="colors")
    monkeypatch.setattr(jobs, "_planned_chapter", lambda *_: chapter)
    monkeypatch.setattr(jobs, "_looked", lambda *_: None)
    monkeypatch.setattr(agent_cut, "source_speech", lambda *_: [])
    monkeypatch.setattr(agent_cut, "load_transcript", lambda *_: None)
    monkeypatch.setattr(agent_cut, "muted_spans", lambda *_: [])
    monkeypatch.setattr(agent_cut, "cut_sheets", lambda *_: [])
    monkeypatch.setattr(agent_cut, "picked_sheets", lambda *_: [])
    monkeypatch.setattr(agent_cut, "clear_edges", lambda clip, *_: (clip, None))

    async def check():
        server = create_server(jobs)
        args = dict(video=video.name, audio=audio.name, music_start=5, duration=4,
                    shots=[s["shot_id"] for s in snapshot["shots"]], needs=[0, 1, 2])

        async def run(**options):
            reply = await server.call_tool("try_cut", dict(args, **options))
            blocks = reply[0] if isinstance(reply, tuple) else reply
            return json.loads(blocks[0].text)

        assert "cut_report" not in await run()
        locked = await run(cut_times=[6.237, None])
        assert locked["cut_report"] == [dict(after_clip=0, requested_song_time=6.237, timeline_time=6.237,
                                             preview_frame=37, fps=30, preview_song_time=6.233333, offset_ms=-3.667)]
        invalid = await run(cut_times=[])
        assert invalid["plan"] is None and "cut_times" in invalid["problems"][0]

        # Reuse the same chapter through the planned-moments path, with no explicit shots.
        chapter["moments"] = [dict(shot=shot, saw="wide: color", role="color") for shot in args.pop("shots")]
        args.pop("needs")
        baseline = await run()
        chapter["moments"][1]["hit"] = 6.737
        intent = await run()
        assert intent["clips"] == baseline["clips"]
        assert "cut_report" not in intent and "event" not in intent["clips"][1]
        assert intent["clips"][1]["at"] == [6.0, 7.5]

        cut = await run(cut_times=[6.737, None])
        assert cut["cut_report"][0]["preview_frame"] == 52
        assert cut["clips"][1]["at"][0] == 6.74
        assert cut["clips"][1]["source"][0] == 10.0

        event = dict(clip=1, source_event=11.2, target_beat=6.737)
        aligned = await run(events=[event])
        assert [c["at"] for c in aligned["clips"]] == [c["at"] for c in intent["clips"]]
        assert aligned["clips"][1]["source"] == [10.47, 11.97]
        assert aligned["clips"][1]["event"] == dict(
            event, preview_frame=52, fps=30, planned_song_time=6.733333, offset_ms=-3.667)
        impossible = await run(events=[event], trims=[None, [10.6, 14.9], None])
        assert impossible["plan"] is None and "event needs source" in impossible["problems"][0]
        protected = await run(events=[dict(event, action_span=[11.1, 11.4])])
        assert protected["clips"][1]["event"]["source_margin_after"] == pytest.approx(11 + 29 / 30 - 11.4)
        conflict = await run(events=[dict(event, action_span=[11.1, 12.1])])
        assert conflict["plan"] is None and "nearest feasible" in conflict["problems"][0]

    try:
        anyio.run(check)
    finally:
        jobs.close()


def test_time_to_music_uses_the_music_file_and_pins_the_window(audio, tmp_path, monkeypatch):
    path, calls = audio
    music = steps.analyze_music_file(path, tmp_path / "music.json")
    calls.clear()
    seen = {}

    def time_sequence(assembly, audio_path, output, *, catalog_path, duration, music_window):
        seen.update(assembly=assembly, duration=duration, window=(music_window.best_start, music_window.best_end))
        return dict(status="planned", plan="p.edit_plan.json")

    monkeypatch.setattr(timing, "time_sequence", time_sequence)
    result = steps.time_to_music("assembly.json", path, tmp_path / "out.mp4", music_start=20, duration=12.5,
                                 catalog="c.sqlite3", music=music)
    assert result["status"] == "planned" and calls == []
    assert seen == dict(assembly="assembly.json", duration=12.5, window=(20, 32.5))


def test_a_window_past_the_song_end_is_refused(audio, tmp_path):
    path, _ = audio
    with pytest.raises(ValueError, match="must lie within the 60.00 s song"):
        steps.time_to_music("assembly.json", path, tmp_path / "out.mp4", music_start=50, duration=15,
                            catalog="c.sqlite3")


def test_every_step_lists_its_inputs_and_whether_it_needs_a_model():
    listed = {s["step"]: s for s in steps.list_steps()}
    local = {"music", "time_to_music", "free_edit", "search", "fallback", "join", "render"}
    model = {"describe", "block_map", "song_plan", "chapter_needs", "check", "pick", "voice_story"}
    assert set(listed) == local | model
    assert {name for name, s in listed.items() if s["needs_model"]} == model
    assert listed["time_to_music"]["needs_model"] is False
    assert listed["time_to_music"]["inputs"]["music"].endswith("(optional)")


@pytest.mark.parametrize("name, inputs, message", [
    ("cut_everything", {}, "Unknown step 'cut_everything'"),
    ("time_to_music", {"audio": "a.mp3"}, "needs assembly, duration, music_start"),
    ("music", {"audio": "a.mp3", "speed": 2}, "unknown: speed"),
    ("time_to_music", dict(assembly="x", audio="a.mp3", music_start="soon", duration=5), "music_start must be a number"),
    ("time_to_music", dict(assembly="x", audio="a.mp3", music_start="nan", duration=5), "finite"),
])
def test_bad_step_requests_say_what_is_wrong(name, inputs, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        steps.run_step(name, inputs, tmp_path / "out.json")


def test_run_step_turns_text_numbers_into_seconds(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(steps, "time_to_music", lambda *a, **kw: seen.update(kw) or dict(status="planned", plan=Path("p")))
    result = steps.run_step("time_to_music", dict(assembly="x", audio="a.mp3", music_start="20", duration="12.5"),
                            tmp_path / "out.mp4")
    assert result == dict(step="time_to_music", status="planned", plan="p")
    assert (seen["music_start"], seen["duration"], seen["music"]) == (20.0, 12.5, None)


def test_mcp_steps_stay_inside_the_workspace(tmp_path, monkeypatch):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    root = tmp_path / "work"
    root.mkdir()
    (root / "a.mp3").write_bytes(b"song")
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")
    jobs = EditJobs(Workspace(root))
    try:
        ran = {}
        monkeypatch.setattr(steps, "run_step", lambda name, inputs, output: ran.update(inputs=inputs, output=output) or {})
        monkeypatch.delenv("CLIPFLOW_LIBRARY_DIR", raising=False)
        monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
        (root / "a.mp4").touch()
        jobs.run_step("search", {"video": "a.mp4", "queries": "city"})
        assert ran["inputs"]["catalog"] == root / ".clipflow-library" / "catalog.sqlite3"
        jobs.run_step("music", {"audio": "a.mp3"})
        assert ran["inputs"]["audio"] == (root / "a.mp3").resolve()
        assert ran["output"].name == "music.json" and ran["output"].parent.parent == (root / "output" / "mcp").resolve()
        with pytest.raises(ValueError, match="inside the configured workspace"):
            jobs.run_step("time_to_music", dict(assembly=str(tmp_path / "outside.json"), audio="a.mp3",
                                                music_start=0, duration=5))
        with pytest.raises(ValueError, match="no such file"):
            jobs.run_step("time_to_music", dict(assembly="missing.json", audio="a.mp3", music_start=0, duration=5))
    finally:
        jobs.close()


def test_cli_step_runs_with_key_value_inputs(monkeypatch, tmp_path, capsys):
    from clipflow.interfaces.cli import main

    monkeypatch.setattr(steps, "run_step", lambda name, inputs, output: dict(step=name, inputs=inputs, out=str(output)))
    assert main(["step", "music", "--in", "audio=a.mp3", "--out", str(tmp_path / "m.json")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["inputs"] == {"audio": "a.mp3"} and printed["out"].endswith("m.json")
    from clipflow.application.mcp.workspace import Workspace

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "shared"))
    search = ["step", "search", "--in", "video=v.mp4", "--in", "queries=city", "--out", "out.json"]
    assert main(search) == 0
    assert json.loads(capsys.readouterr().out)["inputs"]["catalog"] == str(Workspace(tmp_path).catalog())
    assert main(search + ["--in", "catalog=local.db"]) == 0
    assert json.loads(capsys.readouterr().out)["inputs"]["catalog"] == "local.db"
    assert main(["step", "music", "--in", "audio", "--out", "m.json"]) == 1
    assert "key=value" in capsys.readouterr().out


@pytest.mark.parametrize("value, expected", [
    ("Rival kicks; red staff ;", ["Rival kicks", "red staff"]),
    (["Rival kicks"], ["Rival kicks"]),
])
def test_list_inputs_accept_a_list_or_semicolon_text(value, expected, monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(steps, "search_shots", lambda video, queries, output, **kw: seen.update(q=queries, **kw) or {})
    steps.run_step("search", dict(video="v.mp4", queries=value, limit="3"), tmp_path / "hits.json")
    assert seen == dict(q=expected, catalog=steps.DEFAULT_CATALOG, limit=3)


@pytest.mark.parametrize("inputs, message", [
    (dict(video="v.mp4", queries=" ; "), "queries must be a list"),
    (dict(video="v.mp4", queries="x", limit="2.5"), "limit must be a whole number"),
])
def test_bad_list_or_whole_number_is_refused(inputs, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        steps.run_step("search", inputs, tmp_path / "hits.json")


def edit_plan(start, end, music="song.mp3"):
    from clipflow.contracts.plan import EditPlan, TimelineClip

    clip = TimelineClip(asset_path="v.mp4", source_start=0, source_end=end - start, timeline_start=start,
                        timeline_end=end)
    return EditPlan(music_path=music, music_start=start, music_end=end, clips=[clip])


def test_join_writes_one_plan_and_refuses_a_gap(tmp_path):
    paths = []
    for i, (a, b) in enumerate(((0, 2), (2, 5), (6, 8))):
        paths.append(tmp_path / f"ch{i}.edit_plan.json")
        paths[-1].write_text(edit_plan(a, b).model_dump_json(), encoding="utf-8")
    result = steps.run_step("join", dict(plans=f"{paths[0]};{paths[1]}"), tmp_path / "song.edit_plan.json")
    assert result["clips"] == 2
    assert json.loads((tmp_path / "song.edit_plan.json").read_text(encoding="utf-8"))["music_end"] == 5
    with pytest.raises(ValueError, match="gap"):
        steps.run_step("join", dict(plans=[str(p) for p in paths]), tmp_path / "gap.edit_plan.json")


def test_render_refuses_to_overwrite(tmp_path):
    plan = tmp_path / "p.edit_plan.json"
    plan.write_text(edit_plan(0, 2).model_dump_json(), encoding="utf-8")
    (tmp_path / "out.mp4").write_bytes(b"old")
    with pytest.raises(ValueError, match="exists"):
        steps.run_step("render", dict(plan=str(plan)), tmp_path / "out.mp4")


def test_fallback_needs_an_indexed_video(tmp_path, monkeypatch):
    from clipflow import catalog

    class Empty:
        def __init__(self, path): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_source_analysis(self, source_id, version): return None

    monkeypatch.setattr(catalog, "SourceCatalog", Empty)
    (tmp_path / "v.mp4").write_bytes(b"video")
    with pytest.raises(ValueError, match="Index v.mp4 first"):
        steps.fallback_chapter(tmp_path / "v.mp4", tmp_path / "a.mp3", tmp_path / "sel.json",
                               tmp_path / "f.edit_plan.json", music_start=0, duration=5)


def test_mcp_list_inputs_are_checked_one_by_one(tmp_path, monkeypatch):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "a.edit_plan.json").write_text("{}", encoding="utf-8")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        ran = {}
        monkeypatch.setattr(steps, "run_step", lambda name, inputs, output: ran.update(inputs) or {})
        with pytest.raises(ValueError, match="no such file in the workspace: b.edit_plan.json"):
            jobs.run_step("join", dict(plans="a.edit_plan.json;b.edit_plan.json"))
        (tmp_path / "b.edit_plan.json").write_text("{}", encoding="utf-8")
        jobs.run_step("join", dict(plans=["a.edit_plan.json", "b.edit_plan.json"]))
        assert [p.name for p in ran["plans"]] == ["a.edit_plan.json", "b.edit_plan.json"]
    finally:
        jobs.close()


def test_a_model_step_needs_a_provider(tmp_path):
    with pytest.raises(ValueError, match="needs a model; run it through the MCP run_step tool"):
        steps.run_step("check", dict(needs="n.json"), tmp_path / "check.json")


def test_a_model_step_gets_the_provider(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(steps, "check_candidates", lambda needs, output, **kw: seen.update(kw) or {})
    steps.run_step("check", dict(needs="n.json"), tmp_path / "check.json", provider="agent")
    assert seen == dict(provider="agent", catalog=steps.DEFAULT_CATALOG)


def test_pick_needs_the_whole_song_window(tmp_path):
    with pytest.raises(ValueError, match="needs audio, music_start and duration"):
        steps.pick_shots("c.json", tmp_path / "a.json", provider=object(), music_start=3)


def test_mcp_model_step_runs_as_a_job_and_publishes_its_outputs(tmp_path):
    import time

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    class Operations:
        def step(self, job):
            self.job = job
            return dict(step=job.step_name, needs=str(job.step_output))

    (tmp_path / "v.mp4").write_bytes(b"video")
    operations = Operations()
    jobs = EditJobs(Workspace(tmp_path), operations=operations)
    try:
        started = jobs.run_step("chapter_needs", dict(video="v.mp4", brief="Rival falls", duration="20"),
                                model="connected-agent-abc")
        deadline = time.monotonic() + 5
        while jobs.status(started["job_id"])["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        status = jobs.status(started["job_id"])
        assert status["state"] == "completed"
        assert status["outputs"]["needs"].endswith("chapter_needs.json")
        assert operations.job.model.model == "connected-agent-abc"
        assert operations.job.step_inputs["video"] == (tmp_path / "v.mp4").resolve()
        with pytest.raises(ValueError, match="brief must be text"):
            jobs.run_step("chapter_needs", dict(video="v.mp4", brief=" ", duration=20))
    finally:
        jobs.close()


def free_snapshot(lengths):
    shots = [dict(shot_id=f"{i:02d}" * 32, candidate=dict(source_start=10.0 * i, source_end=10.0 * i + length))
             for i, length in enumerate(lengths)]
    return dict(source_id="src", analysis_id="an", shots=shots)


def test_free_edit_bounds_generated_queries_without_changing_shots(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from clipflow.scenes import SceneDescription

    words = [str(i) * 58 for i in range(9)]
    description = SceneDescription(
        scene_id=0, subject=" ".join(words[:4]), action=" ".join(words[4:]),
        final_visible_state="still", action_completion="visible", uncertainty="",
    )
    snapshot = free_snapshot([3.0])
    catalog = SimpleNamespace(
        get_source_analysis=lambda *_: snapshot,
        descriptions_for=lambda _: [dict(status="ready", description=description.model_dump())],
    )
    monkeypatch.setattr("clipflow.catalog.SourceCatalog", lambda _: nullcontext(catalog))
    monkeypatch.setattr(steps, "fingerprint_source", lambda _: "src")
    monkeypatch.setattr(steps, "time_to_music", lambda *args, **kwargs: {})
    result = steps.free_edit("v.mp4", ["00000000"], "a.mp3", tmp_path / "cut.mp4", music_start=0, duration=2)
    saved = json.loads(Path(result["assembly"]).read_text(encoding="utf8"))
    assert saved["parts"][0]["visual_query"] == " ".join(words[:8])
    assert saved["shots"][0]["shot_id"] == snapshot["shots"][0]["shot_id"]


def test_query_limits_preserve_user_input_rules():
    from clipflow.catalog.search import query_terms
    from clipflow.contracts.search import description_query
    from clipflow.dialogue.retrieval.lexical import compile_keyword_query

    assert query_terms("!!!") == []
    with pytest.raises(ValueError, match="keywords"):
        compile_keyword_query("!!!")
    assert description_query("rain rain " + "x" * 65 + " sun") == "rain sun"
    assert compile_keyword_query("rain rain sun") == '"rain" OR "sun"'
    exact = " ".join([str(i) * 64 for i in range(7)] + ["z" * 57])
    assert len(exact) == 512 and description_query(exact) == exact
    for query in (exact + "z", " ".join(map(str, range(17))), "x" * 65):
        for compile_query in (query_terms, compile_keyword_query):
            with pytest.raises(ValueError):
                compile_query(query)


def test_free_shots_resolve_by_prefix_in_the_given_order():
    snapshot = free_snapshot([1, 1, 1])
    picked = steps.resolve_shot_ids(snapshot, ["02020202", "00" * 32])
    assert [s["shot_id"][:2] for s in picked] == ["02", "00"]


@pytest.mark.parametrize("shots, message", [
    (["0000"], "too short"),
    (["09090909"], "not in this video"),
    (["00000000", "00000000"], "used twice"),
])
def test_bad_free_shots_are_refused(shots, message):
    with pytest.raises(ValueError, match=message):
        steps.resolve_shot_ids(free_snapshot([1, 1]), shots)


@pytest.fixture
def cut_window(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from clipflow.catalog import SourceCatalog

    video, audio = tmp_path / "v.mp4", tmp_path / "s.mp3"
    video.write_bytes(b"v")
    audio.write_bytes(b"s")
    snapshot = free_snapshot([5.0, 5.0, 5.0])
    snapshot.update(source_id=steps.fingerprint_source(video), source_path=str(video))
    for shot in snapshot["shots"]:
        shot["candidate"].update(asset_id="v", file_path=str(video))
    monkeypatch.setattr(SourceCatalog, "get_source_analysis", lambda *_: snapshot)
    monkeypatch.setattr(SourceCatalog, "descriptions_for", lambda *_: [])
    monkeypatch.setattr(timing, "cached_safe_spans", lambda *args, **kwargs: {
        str(i): [(i * 10, i * 10 + 5)] for i in range(3)
    })
    track = song().model_copy(update=dict(file_path=str(audio)))
    monkeypatch.setattr(timing, "analyze_music_with_activity", lambda *a, **k: SimpleNamespace(music=track))
    return video, audio, snapshot, track


def test_free_edit_preserves_explicit_cuts_on_replay(tmp_path, cut_window):
    video, audio, snapshot, track = cut_window
    window = dict(music_start=5, duration=4, catalog=tmp_path / "c.db")
    result = steps.free_edit(video, [s["shot_id"] for s in snapshot["shots"]], audio, tmp_path / "cut.mp4",
                             cut_times=[6.237, None], **window)
    replay = steps.time_to_music(result["assembly"], audio, tmp_path / "again.mp4", **window)
    for item in (result, replay):
        plan = json.loads(Path(item["plan"]).read_text(encoding="utf8"))
        assert plan["clips"][0]["timeline_end"] == plan["clips"][1]["timeline_start"] == 6.237
        assert plan["clips"][1]["timeline_end"] in {b.time for b in track.beats}
    assert json.loads(Path(result["assembly"]).read_text(encoding="utf8"))["cut_times"] == [6.237, None]


@pytest.mark.parametrize("times", [[], [6], [5, None], [None, 9], [7, 6], [6, 6], [True, 7], [float("nan"), 8]])
def test_invalid_explicit_cuts_are_rejected(times):
    with pytest.raises(ValueError, match="cut_times"):
        timing._cut_locks(times, 3, 5, 4)


def test_free_assembly_uses_the_sequence_schema_limits():
    from clipflow.application.editing.models import AssemblyDecision, SequenceChapter, SequenceNeed, SequenceOutline

    chapters = SequenceOutline.model_json_schema()["properties"]["chapters"]["maxItems"]
    needs = SequenceChapter.model_json_schema()["properties"]["needs"]["maxItems"]
    chars = SequenceNeed.model_json_schema()["properties"]["purpose"]["maxLength"]
    count = chapters * needs
    assert steps.MAX_FREE_SHOTS == count
    assert AssemblyDecision.model_json_schema()["properties"]["reasons"]["maxItems"] == count
    snapshot = free_snapshot([2.0] * (count + 1))
    ids = [s["shot_id"] for s in snapshot["shots"]]
    picked = steps.resolve_shot_ids(snapshot, ids[:count])
    assembly = steps.free_assembly(snapshot, picked, ["x"] * count, float(count), 0.5,
                                   purposes=["a" * (chars + 1)] * count)
    assert [len(ch["needs"]) for ch in assembly["chapters"]] == [needs] * chapters
    assert all(part["purpose"] == "a" * chars for part in assembly["parts"])
    with pytest.raises(ValueError, match=f"At most {count} shots"):
        steps.resolve_shot_ids(snapshot, ids)


def test_free_assembly_keeps_order_and_passes_the_timing_check():
    from clipflow.application.editing.validation import timed_assembly_options

    snapshot = free_snapshot([1.5] * 10)
    shots = snapshot["shots"][::-1]
    assembly = steps.free_assembly(snapshot, shots, ["Rival kicks"] * 10, 8.0, 0.5)
    assert [s["shot_id"] for s in assembly["shots"]] == [s["shot_id"] for s in shots]
    assert [len(c["needs"]) for c in assembly["chapters"]] == [5, 5]
    options = timed_assembly_options(assembly, {s["shot_id"] for s in shots}, 8.0)
    assert options["chapter_durations"] == [4.0, 4.0]


def test_free_assembly_passes_playback_capacity_to_music_timing():
    from clipflow.application.editing.validation import timed_assembly_options

    snapshot = free_snapshot([0.4, 1.2, 2.2])
    shots = snapshot["shots"]
    ids = {s["shot_id"] for s in shots}
    assembly = steps.free_assembly(snapshot, shots, ["x"] * 3, 3, 0.5,
                                   holds=[1, 1, 1], speeds=[0.25, None, 2])
    assert timed_assembly_options(assembly, ids, 3)["speeds"] == [0.25, 1.0, 2.0]
    assert assembly["shots"][0]["source_end"] == 0.4
    for invalid in ([1], [1, None, 2], [1, False, 1], [1, 0, 1]):
        with pytest.raises(ValueError, match="Playback speeds"):
            timed_assembly_options(dict(assembly, speeds=invalid), ids, 3)


def test_free_assembly_normal_speeds_preserve_output_and_fast_shots_reduce_capacity():
    snapshot = free_snapshot([1.2] * 3)
    args = (snapshot, snapshot["shots"], ["x"] * 3, 3, 0.5)
    assert steps.free_assembly(*args, speeds=[1, None, 1]) == steps.free_assembly(*args)
    with pytest.raises(ValueError, match="Shots cover"):
        steps.free_assembly(*args, speeds=[2, 2, 2])


def test_free_assembly_keeps_the_brief_as_its_theme():
    snapshot = free_snapshot([1.5] * 4)
    briefed = steps.free_assembly(snapshot, snapshot["shots"], ["x"] * 4, 4.0, 0.5, brief=" Hero, dark ")
    assert briefed["theme"] == "Hero, dark" and briefed["summary"] == steps.FREE_EDIT_SUMMARY
    assert steps.free_assembly(snapshot, snapshot["shots"], ["x"] * 4, 4.0, 0.5)["theme"] == steps.FREE_EDIT_SUMMARY
    planned = steps.free_assembly(snapshot, snapshot["shots"], ["x"] * 4, 4.0, 0.5, purposes=["a", "b", "c", "d"])
    assert [n["purpose"] for c in planned["chapters"] for n in c["needs"]] == ["a", "b", "c", "d"]


@pytest.mark.parametrize("lengths, duration, message", [
    ([0.4, 2], 2, "shorter than 0.5"),
    ([1, 1], 5, "cover 1.9 of 5 s"),
    ([1] * 5, 2, "5 shots need at least 2.5 s"),
])
def test_free_assembly_explains_shots_that_cannot_fill_the_window(lengths, duration, message):
    snapshot = free_snapshot(lengths)
    with pytest.raises(ValueError, match=message):
        steps.free_assembly(snapshot, snapshot["shots"], ["x"] * len(lengths), duration, 0.5)


def test_free_assembly_keeps_the_ending_hold_for_timing():
    from clipflow.application.editing.validation import timed_assembly_options

    snapshot = free_snapshot([1.5] * 3 + [1.2])
    ids = {s["shot_id"] for s in snapshot["shots"]}
    ending = steps.free_assembly(snapshot, snapshot["shots"], ["x"] * 4, 4.0, 0.5, final_hold=1.5)
    # Preserve the requested hold even when timing must skip it for this 1.2 s shot.
    assert ending["final_hold"] == 1.5
    assert timed_assembly_options(ending, ids, 4.0)["final_hold"] == ending["final_hold"]
    plain = steps.free_assembly(snapshot, snapshot["shots"], ["x"] * 4, 4.0, 0.5)
    assert "final_hold" not in plain and "final_hold" not in timed_assembly_options(plain, ids, 4.0)
    with pytest.raises(ValueError, match="4 shots need at least 2.5 s"):
        steps.free_assembly(free_snapshot([3] * 4), free_snapshot([3] * 4)["shots"], ["x"] * 4, 2.4, 0.5,
                            final_hold=1.0)


def test_free_assembly_keeps_only_the_trimmed_part_of_a_shot():
    snapshot = free_snapshot([3.0] * 3)
    shots = snapshot["shots"]
    a = shots[1]["candidate"]["source_start"]
    assembly = steps.free_assembly(snapshot, shots, ["x"] * 3, 4.0, 0.5, trims=[None, [a + 0.5, a + 2.0], None])
    assert "trim" not in assembly["shots"][0] and assembly["shots"][1]["trim"] == [a + 0.5, a + 2.0]
    # The indexed range stays for timing's checks; only trim narrows the shot.
    assert assembly["shots"][1]["source_start"] == a
    with pytest.raises(ValueError, match="shorter than 0.5"):
        steps.free_assembly(snapshot, shots, ["x"] * 3, 4.0, 0.5, trims=[None, [a + 0.5, a + 0.9], None])
    with pytest.raises(ValueError, match=r"must be \[in, out\] inside"):
        steps.free_assembly(snapshot, shots, ["x"] * 3, 4.0, 0.5, trims=[None, [a - 1.0, a + 2.0], None])
    with pytest.raises(ValueError, match="one \\[in, out\\] or null per shot"):
        steps.free_assembly(snapshot, shots, ["x"] * 3, 4.0, 0.5, trims=[None])


def test_trimmed_safe_spans_keep_the_part_the_agent_chose():
    from clipflow.application.editing.timing import trim_safe_spans

    safe = {"0": [(10.0, 16.0)], "1": [(20.0, 22.0), (22.5, 26.0)]}
    trimmed = trim_safe_spans(safe, [dict(trim=[10.9, 15.1]), dict(trim=[21.0, 23.0])])
    assert trimmed == {"0": [(10.9, 15.1)], "1": [(21.0, 22.0), (22.5, 23.0)]}
    assert trim_safe_spans(safe, [{}, {}]) == safe and safe["0"] == [(10.0, 16.0)]


def test_desired_holds_fill_the_rest_evenly_and_scale_to_the_duration():
    assert steps.desired_holds([2.0, None, None], [3.0] * 3, 4.0, 0.5) == [2.0, 1.0, 1.0]
    # The wishes add up to 6 s for 4 s of music: every hold shrinks by the same factor.
    assert steps.desired_holds([3.0, 1.5, 1.5], [3.0] * 3, 4.0, 0.5) == [2.0, 1.0, 1.0]
    # Nothing is left for the free shot: it keeps the minimum and the rest scales.
    assert steps.desired_holds([2.0, 2.0, None], [3.0] * 3, 4.0, 0.5) == pytest.approx([1.778, 1.778, 0.444])
    with pytest.raises(ValueError, match="give holds"):
        steps.desired_holds([1.0], [3.0] * 3, 4.0, 0.5)
    with pytest.raises(ValueError, match="hold 0.3 of shot 1 must be 0.5-3.0 s"):
        steps.desired_holds([None, 0.3, None], [3.0] * 3, 4.0, 0.5)
    with pytest.raises(ValueError, match="hold 4 of shot 0"):
        steps.desired_holds([4, None, None], [3.0] * 3, 4.0, 0.5)


def test_free_assembly_keeps_holds_and_moves_chapter_budgets_with_them():
    from clipflow.application.editing.validation import timed_assembly_options

    snapshot = free_snapshot([3.0] * 10)
    shots = snapshot["shots"]
    holds = [1.0] * 5 + [None] * 5
    assembly = steps.free_assembly(snapshot, shots, ["x"] * 10, 8.0, 0.5, holds=holds)
    assert assembly["holds"] == [1.0] * 5 + [0.6] * 5
    options = timed_assembly_options(assembly, {s["shot_id"] for s in shots}, 8.0)
    assert options["chapter_durations"] == pytest.approx([5.0, 3.0]) and options["holds"] == assembly["holds"]
    assert "holds" not in steps.free_assembly(snapshot, shots, ["x"] * 10, 8.0, 0.5)


def test_a_shot_used_twice_needs_its_own_trim_on_each_use():
    from clipflow.application.editing.timing import repeats_keep_apart

    snapshot = free_snapshot([8.0, 3.0])
    long, short = snapshot["shots"]
    twice = steps.resolve_shot_ids(snapshot, ["00000000", "01010101", "00000000"], allow_repeats=True)
    assembly = steps.free_assembly(snapshot, twice, ["x"] * 3, 6.0, 0.5, trims=[[0.0, 3.0], None, [5.0, 8.0]])
    assert [s["shot_id"] for s in assembly["shots"]] == [long["shot_id"], short["shot_id"], long["shot_id"]]
    assert repeats_keep_apart(assembly["shots"])
    with pytest.raises(ValueError, match="give each use its own trim"):
        steps.free_assembly(snapshot, twice, ["x"] * 3, 6.0, 0.5, trims=[[0.0, 3.0], None, None])
    with pytest.raises(ValueError, match="overlapping trims"):
        steps.free_assembly(snapshot, twice, ["x"] * 3, 6.0, 0.5, trims=[[0.0, 5.0], None, [4.0, 8.0]])
    assert not repeats_keep_apart([dict(shot_id="a", trim=[0, 3]), dict(shot_id="a")])
    assert not repeats_keep_apart([dict(shot_id="a", trim=[0, 3]), dict(shot_id="a", trim=[2.99, 5])])


def test_short_footage_names_what_the_trims_leave_out():
    snapshot = free_snapshot([3.0, 3.0])
    with pytest.raises(ValueError, match=r"Shots cover 2\.9 of 4 s; add shots or shorten; your trims leave out "
                                         r"2\.0 s of clip 0, 1\.0 s of clip 1: widen them"):
        steps.free_assembly(snapshot, snapshot["shots"], ["x"] * 2, 4.0, 0.5,
                            trims=[[0.0, 1.0], [10.0, 12.0]])
