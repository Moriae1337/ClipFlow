"""Whole-song edits run chapters in music order, keep drafts and stop with the chapter that failed."""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def outline(output, durations=(20.0, 25.0, 30.0)):
    chapters, start = [], 0.0
    for i, duration in enumerate(durations):
        name = f"chapter-{i}.block_selection.json"
        (output / name).write_text("{}", encoding="utf-8")
        chapters.append(dict(index=i, title=f"Part {i}", purpose=f"Purpose {i}", music_start=start,
                             duration=duration, selection=name))
        start += duration
    path = output / "map_outline.json"
    path.write_text(json.dumps(dict(status="ready", chapters=chapters)), encoding="utf-8")
    return dict(output=str(path))


@pytest.fixture
def song(tmp_path, monkeypatch):
    """Patch every media step; ``calls`` records chapter edits and ``statuses`` sets their results."""
    from clipflow.application.editing import block_map, fallback, join, map_outline, timing
    from clipflow.application import generate
    from clipflow.application.sources import indexing
    import clipflow.catalog as catalog
    import clipflow.rendering as rendering
    from clipflow.contracts import plan as plan_module

    calls, statuses, joined = [], {}, []
    lock = threading.Lock()
    song_seconds = SimpleNamespace(value=1000.0)

    def check_windows(audio, windows):
        for start, duration in windows:
            if start + duration > song_seconds.value:
                raise ValueError(f"Music window {start:g}-{start + duration:g} s must lie within the song")

    monkeypatch.setattr(timing, "check_music_windows", check_windows)
    monkeypatch.setattr(timing, "analyze_music_with_activity", lambda *a, **k: SimpleNamespace(music="song"))
    fallbacks = []

    def fallback_plan(snapshot, selection, music, start, end, video, music_path, used=()):
        fallbacks.append((start, end, list(used)))
        return SimpleNamespace(model_dump=lambda mode: dict(start=start))

    monkeypatch.setattr(fallback, "fallback_chapter_plan", fallback_plan)
    monkeypatch.setattr(catalog, "fingerprint_source", lambda path: "src")

    class Catalog:
        def __init__(self, path): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_source_analysis(self, source_id, version): return dict(analysis_id="an")

    monkeypatch.setattr(catalog, "SourceCatalog", Catalog)
    monkeypatch.setattr(indexing, "index_source", lambda *a, **k: calls.append("index"))
    monkeypatch.setattr(block_map, "map_source_blocks",
                        lambda video, db, provider, output_path, workers: calls.append("map")
                        or Path(output_path).write_text("{}", encoding="utf-8"))
    episode_plans = []
    monkeypatch.setattr(map_outline, "outline_map",
                        lambda block_map, audio, db, brief, provider, output_dir, episode_map_path=None, voice_lines=None:
                        episode_plans.append(episode_map_path) or outline(Path(output_dir)))

    def generate_edit(video, audio, output, **kw):
        name = Path(kw["block_selection_path"]).name
        with lock:
            calls.append((kw["music_start"], kw["duration"], kw["theme"], name))
        # Chapters run side by side, so statuses are keyed by chapter, not by call order.
        status = statuses.get(int(name.split("-")[1].split(".")[0]), "planned")
        if status == "raise":
            raise ValueError("No music-event assignment fits every source capacity")
        if status == "bug":
            raise TypeError("unsupported format string passed to NoneType.__format__")
        if status == "silent":
            raise TimeoutError("Connected agent did not answer before the model deadline")
        plan = Path(output).with_suffix(".edit_plan.json")
        plan.write_text(json.dumps(dict(start=kw["music_start"])), encoding="utf-8")
        review = [dict(part_index=0, verdict="rejected")] if status == "draft_needs_review" else []
        return dict(status=status, plan=str(plan), **(dict(review=review) if review else {}))

    monkeypatch.setattr(generate, "generate_edit", generate_edit)
    monkeypatch.setattr(plan_module.EditPlan, "model_validate_json",
                        classmethod(lambda cls, text: SimpleNamespace(
                            start=json.loads(text)["start"], music_start=json.loads(text)["start"], music_end=0.0,
                            dialogue_overlays=[], clips=[SimpleNamespace(source_start=1, source_end=2)],
                            model_dump=lambda mode: json.loads(text))))
    monkeypatch.setattr(join, "join_edit_plans", lambda plans: joined.append([p.start for p in plans]) or plans[0])
    monkeypatch.setattr(rendering, "render_preview", lambda plan, path: (Path(path).write_bytes(b"mp4"), path)[1])
    import clipflow.application.editing.effects as effects_module
    import clipflow.bootstrap as bootstrap

    effects = []
    monkeypatch.setattr(bootstrap, "create_effects_separator", lambda: "separator")
    monkeypatch.setattr(effects_module, "add_source_effects",
                        lambda plan, song, work, separator: effects.append((Path(song).name, separator)) or None)
    (tmp_path / "catalog.sqlite3").write_bytes(b"")
    return SimpleNamespace(calls=calls, statuses=statuses, joined=joined, root=tmp_path, song_seconds=song_seconds,
                           fallbacks=fallbacks, episode_plans=episode_plans, effects=effects)


def run(song, **kw):
    from clipflow.application.editing.song import make_song_edit

    out = song.root / "run"
    out.mkdir(exist_ok=True)
    return make_song_edit(song.root / "v.mp4", song.root / "a.mp3", out, catalog_path=song.root / "catalog.sqlite3",
                          brief="Brief", provider=object(), **kw)


def test_chapters_run_in_music_order_then_join_and_render(song):
    result = run(song)
    assert song.calls[0] == "map"
    assert sorted(song.calls[1:]) == [(0.0, 20.0, "Purpose 0", "chapter-0.block_selection.json"),
                              (20.0, 25.0, "Purpose 1", "chapter-1.block_selection.json"),
                              (45.0, 30.0, "Purpose 2", "chapter-2.block_selection.json")]
    assert song.joined == [[0.0, 20.0, 45.0]]
    assert result["status"] == "completed" and Path(result["preview"]).read_bytes() == b"mp4"
    assert json.loads(Path(result["plan"]).read_text(encoding="utf-8")) == dict(start=0.0)


def test_draft_chapters_are_kept_and_their_review_is_collected(song):
    song.statuses[1] = "draft_needs_review"
    result = run(song)
    assert result["status"] == "draft_needs_review"
    assert result["review"] == [dict(part_index=0, verdict="rejected", chapter_index=1)]
    assert [c["status"] for c in result["chapters"]] == ["planned", "draft_needs_review", "planned"]


@pytest.mark.parametrize("status, reason", [
    ("insufficient_capacity", "insufficient_capacity"),
    ("raise", "ValueError: No music-event assignment fits every source capacity"),
    # Live ea8b: a TypeError in one chapter stopped a song with two finished chapters.
    ("bug", "TypeError: unsupported format string passed to NoneType.__format__"),
])
def test_a_failed_chapter_becomes_block_footage_and_the_song_is_still_joined(song, status, reason):
    # Never cut the song: b1b51267 delivered nothing although six of seven chapters were planned.
    song.statuses[1] = status
    result = run(song)
    assert song.joined == [[0.0, 20.0, 45.0]]
    assert song.fallbacks == [(20.0, 45.0, [(1, 2)])]
    assert result["status"] == "draft_needs_review"
    assert result["review"] == [dict(fallback=True, reason=reason, chapter_index=1)]
    assert result["chapters"][1]["plan"].endswith("chapter-1.fallback.edit_plan.json")


def test_two_chapters_are_edited_at_once_and_joined_in_music_order(song, monkeypatch):
    # One agent answers one request at a time; a second chapter keeps it busy while ClipFlow
    # prepares scenes locally (33c6c1bb: 14 of 64 min were local work with the agent idle).
    from clipflow.application import generate

    planned = generate.generate_edit
    second_started = threading.Event()

    def overlapping(video, audio, output, **kw):
        if kw["music_start"] == 0.0:
            assert second_started.wait(5), "chapter 1 never started while chapter 0 was running"
        else:
            second_started.set()
        return planned(video, audio, output, **kw)

    monkeypatch.setattr(generate, "generate_edit", overlapping)
    result = run(song)
    assert song.joined == [[0.0, 20.0, 45.0]]
    assert [c["index"] for c in result["chapters"]] == [0, 1, 2]


def test_one_chapter_worker_keeps_chapters_strictly_in_order(song):
    run(song, chapter_workers=1)
    assert [c[0] for c in song.calls[1:]] == [0.0, 20.0, 45.0]

def test_a_silent_agent_still_stops_the_song_so_it_can_resume(song):
    song.statuses[1] = "silent"
    with pytest.raises(TimeoutError):
        run(song)
    assert song.joined == []


def test_cancellation_still_stops_the_song(song, monkeypatch):
    from clipflow.application import generate

    def cancelled(*a, **k):
        raise RuntimeError("Edit cancelled")

    monkeypatch.setattr(generate, "generate_edit", cancelled)
    with pytest.raises(RuntimeError, match="cancelled"):
        run(song)
    assert song.joined == []


def test_a_chapter_past_the_song_end_stops_before_any_chapter(song):
    # Live b1b51267: the last chapter ended 0.5 ms past the song and failed after 40 minutes.
    song.song_seconds.value = 74.9
    with pytest.raises(ValueError, match="must lie within"):
        run(song)
    assert not [c for c in song.calls if isinstance(c, tuple)]


def test_the_window_check_measures_the_real_song(monkeypatch):
    from clipflow.application.editing import timing

    monkeypatch.setattr(timing, "analyze_music_with_activity",
                        lambda *a, **k: SimpleNamespace(music=SimpleNamespace(duration=206.3325)))
    timing.check_music_windows("a.mp3", [(0, 29.3), (177.109, 29.223)])
    with pytest.raises(ValueError, match="177.109-206.333 s must lie within the 206.33 s song"):
        timing.check_music_windows("a.mp3", [(0, 29.3), (177.109, 29.224)])


def test_a_finished_block_map_of_the_same_analysis_is_reused(song):
    from clipflow.application.editing.song import find_block_map

    def write(name, **data):
        path = song.root / name
        path.write_text(json.dumps(dict(dict(source_id="src", analysis_id="an", blocks=[{}], blocks_total=1), **data)))
        return path

    partial = write("partial.json", blocks_total=2)
    other = write("other.json", analysis_id="old")
    ready = write("ready.json")
    assert find_block_map([partial, other, ready], "src", "an") == ready
    result = run(song, block_maps=[partial, other, ready])
    assert "map" not in song.calls and result["block_map"] == str(ready)


def test_long_start_edit_without_chapters_points_to_the_song_edit(tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError, match="start_song_edit"):
            jobs.start_edit(["v.mp4"], "a.mp3", duration=60)
    finally:
        jobs.close()


def test_song_job_publishes_the_joined_plan_and_draft_review(tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "a.mp3").write_bytes(b"a")
    report = tmp_path / "song.result.json"
    report.write_text(json.dumps(dict(review=[{}, {}])), encoding="utf-8")

    class Operations:
        def song(self, job, progress, **kw):
            progress(50, "Chapter 1/2")
            return "joined plan", dict(plan="p.json", preview="song.mp4", draft_review=str(report))

    jobs = EditJobs(Workspace(tmp_path), operations=Operations())
    try:
        job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
        deadline = time.monotonic() + 10
        while jobs.status(job_id)["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        status = jobs.status(job_id)
        assert status["state"] == "completed", status["error"]
        assert status["outputs"]["preview"] == "song.mp4"
        assert status["message"] == "Song completed as a draft: 2 shot(s) need review"
        with pytest.raises(ValueError, match="Brief"):
            jobs.start_song_edit("v.mp4", "a.mp3", " ")
    finally:
        jobs.close()


@pytest.mark.parametrize("scope", ["images", "all"])
def test_agent_song_does_not_resume_a_retired_provider_run(tmp_path, scope):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    request = dict(video="v.mp4", audio="a.wav", brief="Portrait", catalog="library.sqlite3")
    old = dict(request, model="old-agent", vision_provider="local")
    if scope == "all":
        old["model_scope"] = scope
    directory = tmp_path / "output" / "mcp" / "previous"
    directory.mkdir(parents=True)
    (directory / "song.request.json").write_text(json.dumps(old), encoding="utf-8")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        assert jobs._unfinished_song_model(request) is None
    finally:
        jobs.close()


def test_a_failed_song_job_is_resumed_with_its_answers_and_tells_the_agent_to_stop(tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "a.mp3").write_bytes(b"a")
    models = []

    class Operations:
        def song(self, job, progress, **kw):
            models.append(job.model.model)
            raise ValueError("Music window past the song")

    def finished(jobs, job_id):
        deadline = time.monotonic() + 10
        while jobs.status(job_id)["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        return jobs.status(job_id)

    jobs = EditJobs(Workspace(tmp_path), operations=Operations())
    try:
        first = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
        status = finished(jobs, first)
        # b1b51267: after a failure the agent began reading ClipFlow code.
        assert status["state"] == "failed" and "do not read or change ClipFlow code" in status["message"]
        assert "resumes from finished chapters" in status["message"]
        second = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")
        assert second["message"] == f"Resuming the whole-song edit with the answers of job {first}"
        finished(jobs, second["job_id"])
        assert models == [f"connected-agent-{first}"] * 2
        finished(jobs, jobs.start_song_edit("v.mp4", "a.mp3", "Other brief")["job_id"])
        assert models[-1] != models[0]
        # A finished song is not resumed: the next run asks afresh.
        for name in (first, second["job_id"]):
            (tmp_path / "output" / "mcp" / name / "song.result.json").write_text("{}", encoding="utf-8")
        third = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")
        finished(jobs, third["job_id"])
        assert third["message"] == "Starting the whole-song edit" and models[-1] == f"connected-agent-{third['job_id']}"
        jobs.warning = "Another ClipFlow MCP server is running"
        assert jobs.status(third["job_id"])["warning"] == jobs.warning
    finally:
        jobs.close()


def test_brief_parts_missing_from_the_video_reach_the_result(song, monkeypatch):
    # 33c6c1bb: the outline knew the death scene was missing, but the result never said so.
    from clipflow.application.editing import map_outline

    def with_gap(block_map, audio, db, brief, provider, output_dir, episode_map_path=None, voice_lines=None):
        planned = outline(Path(output_dir))
        data = json.loads(Path(planned["output"]).read_text(encoding="utf-8"))
        data["unmet_brief_parts"] = ["The body turning to ash"]
        Path(planned["output"]).write_text(json.dumps(data), encoding="utf-8")
        return planned

    monkeypatch.setattr(map_outline, "outline_map", with_gap)
    result = run(song)
    assert result["unmet_brief_parts"] == ["The body turning to ash"]
    report = json.loads((song.root / "run" / "song.result.json").read_text(encoding="utf-8"))
    assert report["unmet_brief_parts"] == ["The body turning to ash"]


def test_song_job_tells_the_agent_what_the_video_lacks(tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "a.mp3").write_bytes(b"a")

    class Operations:
        def song(self, job, progress, **kw):
            return "joined plan", dict(preview="song.mp4", unmet_brief_parts=["The body turning to ash"])

    jobs = EditJobs(Workspace(tmp_path), operations=Operations())
    try:
        job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
        deadline = time.monotonic() + 10
        while jobs.status(job_id)["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        status = jobs.status(job_id)
        assert status["message"] == "Song completed. Not found in the video, tell the user: The body turning to ash"
    finally:
        jobs.close()


def test_each_planned_chapter_publishes_a_preview_as_it_finishes(song):
    ready = []
    run(song, chapter_ready=ready.append)
    assert sorted(c["index"] for c in ready) == [0, 1, 2]
    first = next(c for c in ready if c["index"] == 0)
    assert (first["start"], first["end"], first["status"], first["review"]) == (0.0, 20.0, "planned", 0)
    assert first["preview"].endswith("chapter-0.preview.mp4") and Path(first["preview"]).read_bytes() == b"mp4"


def test_a_failed_preview_never_stops_the_song(song, monkeypatch):
    import clipflow.rendering as rendering

    def render(plan, path):
        if "preview" in Path(path).name:
            raise RuntimeError("ffmpeg failed")
        Path(path).write_bytes(b"mp4")
        return path

    monkeypatch.setattr(rendering, "render_preview", render)
    ready = []
    result = run(song, chapter_ready=ready.append)
    assert ready == [] and result["status"] == "completed"
    assert song.joined == [[0.0, 20.0, 45.0]]


def test_song_job_status_shows_chapter_previews_while_it_runs(tmp_path):
    import threading
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "a.mp3").write_bytes(b"a")
    seen, finish = threading.Event(), threading.Event()

    class Operations:
        def song(self, job, progress, chapter_ready, **kw):
            chapter_ready(dict(index=0, preview="chapter-0.preview.mp4"))
            seen.set()
            assert finish.wait(5)
            return "joined plan", dict(preview="song.mp4")

    jobs = EditJobs(Workspace(tmp_path), operations=Operations())
    try:
        job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
        assert seen.wait(5)
        status = jobs.status(job_id)
        assert status["state"] == "running"
        assert status["outputs"]["chapters_ready"] == [dict(index=0, preview="chapter-0.preview.mp4")]
        finish.set()
        deadline = time.monotonic() + 10
        while jobs.status(job_id)["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert jobs.status(job_id)["outputs"]["chapters_ready"][0]["index"] == 0
    finally:
        finish.set()
        jobs.close()


def test_a_song_waits_for_the_agent_and_names_itself_when_busy(tmp_path, monkeypatch):
    # 0846d8d1: the agent answered the user, ended its turn, and the 30-min deadline killed the song.
    import threading
    from clipflow.application.mcp.jobs import EditJobs, SONG_REQUEST_TIMEOUT_SECONDS
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "a.mp3").write_bytes(b"a")
    started, finish, deadlines = threading.Event(), threading.Event(), []

    class Operations:
        def song(self, job, progress, **kw):
            deadlines.append(job.model.timeout_seconds)
            started.set()
            assert finish.wait(5)
            return "joined plan", dict(preview="song.mp4")

    jobs = EditJobs(Workspace(tmp_path), operations=Operations())
    try:
        job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
        assert started.wait(5)
        assert deadlines == [SONG_REQUEST_TIMEOUT_SECONDS] and SONG_REQUEST_TIMEOUT_SECONDS >= 6 * 3600
        with pytest.raises(RuntimeError, match=f"job {job_id}.*If the user asked to stop it"):
            jobs.start_song_edit("v.mp4", "a.mp3", "Brief")
    finally:
        finish.set()
        jobs.close()


def test_status_shows_how_long_the_job_waits_for_the_agent(monkeypatch):
    from clipflow.application.mcp import bridge as bridge_module
    from clipflow.application.mcp.bridge import ConnectedModel, _PendingRequest

    now = [100.0]
    monkeypatch.setattr(bridge_module.time, "monotonic", lambda: now[0])
    model = ConnectedModel(max_pending=2)
    assert model.waiting_seconds() == 0.0
    model._requests["a"] = _PendingRequest(request=None, repair_hint=None, published=100.0)
    now[0] = 100.0 + 14 * 60
    assert model.waiting_seconds() == 14 * 60
    model._requests["a"].answer = "{}"
    assert model.waiting_seconds() == 0.0


def test_status_hint_appears_after_two_minutes_without_answers(tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    jobs = EditJobs(Workspace(tmp_path))
    job = SimpleNamespace(
        job_id="j", state="running", operation="song", operation_state="running", percent=50, message="m",
        error=None, cancelled=False, directory=tmp_path, outputs={}, scene_workers=4, description_workers=4,
        revisions=[],
        model=SimpleNamespace(pending_ids=lambda: ["r"], waiting_seconds=lambda: 14 * 60),
    )
    try:
        status = jobs._snapshot(job)
        assert status["waiting_seconds"] == 840 and status["hint"].startswith("No answer for 14 min")
        job.model = SimpleNamespace(pending_ids=lambda: ["r"], waiting_seconds=lambda: 30)
        assert "hint" not in jobs._snapshot(job)
    finally:
        jobs.close()


class Corrections:
    """Hand out queued corrections like the job does; ``at_close`` arrives only with the last call."""

    def __init__(self, *items, at_close=()):
        self.items, self.at_close, self.closed, self.finished = list(items), list(at_close), False, []

    def __call__(self, blocked, close):
        for item in self.items:
            if item["chapter"] not in blocked:
                self.items.remove(item)
                return item
        if close and self.at_close:
            return self.at_close.pop(0)
        self.closed = self.closed or close
        return None


def correction(chapter, note, version=1):
    return dict(chapter=chapter, note=note, version=version)


def themes(song):
    return [c[2] for c in song.calls if isinstance(c, tuple)]


def test_a_correction_runs_before_chapters_that_have_not_started(song):
    queue = Corrections(correction(0, "closer shots"))
    ready = []
    result = run(song, chapter_workers=1, next_revision=queue, revision_finished=queue.finished.append,
                 chapter_ready=ready.append)
    assert themes(song) == ["Purpose 0", "Purpose 0\nUser correction: closer shots", "Purpose 1", "Purpose 2"]
    assert result["chapters"][0]["version"] == 1 and result["chapters"][0]["plan"].endswith("chapter-0.r1.edit_plan.json")
    assert [(c["index"], c["version"]) for c in ready] == [(0, 0), (0, 1), (1, 0), (2, 0)]
    assert ready[1]["preview"].endswith("chapter-0.r1.preview.mp4")
    assert queue.finished == [dict(correction(0, "closer shots"), state="done", status="planned")]
    assert queue.closed and song.joined == [[0.0, 20.0, 45.0]]


def test_a_worse_correction_keeps_the_previous_version(song, monkeypatch):
    from clipflow.application import generate

    planned = generate.generate_edit

    def edit(video, audio, output, **kw):
        if "User correction" in kw["theme"]:
            raise ValueError("No music-event assignment fits every source capacity")
        return planned(video, audio, output, **kw)

    monkeypatch.setattr(generate, "generate_edit", edit)
    queue = Corrections(correction(0, "faster"))
    result = run(song, chapter_workers=1, next_revision=queue, revision_finished=queue.finished.append)
    assert result["chapters"][0]["version"] == 0 and result["chapters"][0]["plan"].endswith("chapter-0.edit_plan.json")
    assert queue.finished[0]["state"] == "kept_previous" and queue.finished[0]["reason"].startswith("ValueError")


def test_a_second_correction_keeps_the_first_note(song):
    queue = Corrections(correction(0, "closer shots"), correction(0, "faster", version=2))
    result = run(song, chapter_workers=1, next_revision=queue, revision_finished=queue.finished.append)
    assert themes(song)[2] == "Purpose 0\nUser correction: closer shots\nUser correction: faster"
    assert result["chapters"][0]["version"] == 2
    assert [f["state"] for f in queue.finished] == ["done", "done"]


def test_a_failed_chapter_can_be_corrected_instead_of_falling_back(song, monkeypatch):
    from clipflow.application import generate

    planned = generate.generate_edit

    def edit(video, audio, output, **kw):
        if kw["theme"] == "Purpose 1":
            raise ValueError("Search found nothing for the need")
        return planned(video, audio, output, **kw)

    monkeypatch.setattr(generate, "generate_edit", edit)
    ready = []
    queue = Corrections(correction(1, "use the water fight"))
    result = run(song, next_revision=queue, revision_finished=queue.finished.append, chapter_ready=ready.append)
    failed = next(c for c in ready if c["index"] == 1 and c["version"] == 0)
    assert failed["status"] == "failed" and "Search found nothing" in failed["error"] and "preview" not in failed
    assert result["chapters"][1]["version"] == 1 and result["status"] == "completed" and song.fallbacks == []


def test_a_correction_queued_at_the_join_still_runs_and_then_intake_closes(song):
    queue = Corrections(at_close=[correction(2, "end on the calm water")])
    result = run(song, next_revision=queue, revision_finished=queue.finished.append)
    assert themes(song)[-1] == "Purpose 2\nUser correction: end on the calm water"
    assert result["chapters"][2]["version"] == 1 and queue.closed


class RevisingSong:
    """A fake song operation that plans two chapters and serves corrections when the test allows."""

    def __init__(self):
        self.planned, self.finish, self.models, self.received = threading.Event(), threading.Event(), [], []

    def song(self, job, progress, chapter_ready, next_revision, revision_finished):
        self.models.append((job.model.model, [dict(r) for r in job.revisions]))
        (job.directory / "map_outline.json").write_text(json.dumps(dict(chapters=[{}, {}])), encoding="utf-8")
        chapter_ready(dict(index=0, version=0, preview="chapter-0.preview.mp4"))
        self.planned.set()
        assert self.finish.wait(5)
        while (revision := next_revision(set(), False)) is not None:
            self.received.append(revision)
            revision_finished(dict(revision, state="done", status="planned"))
        assert next_revision(set(), True) is None
        return "joined plan", dict(preview="song.mp4")


@pytest.fixture
def song_jobs(tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "a.mp3").write_bytes(b"a")
    fake = RevisingSong()
    jobs = EditJobs(Workspace(tmp_path), operations=fake)
    yield jobs, fake
    fake.finish.set()
    jobs.close()


def wait_done(jobs, job_id):
    deadline = time.monotonic() + 10
    while jobs.status(job_id)["state"] in ("running", "awaiting_model") and time.monotonic() < deadline:
        time.sleep(0.02)
    return jobs.status(job_id)


def test_the_agent_queues_a_correction_while_the_song_runs(song_jobs):
    jobs, fake = song_jobs
    job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
    assert fake.planned.wait(5)
    queued = jobs.revise_chapter(job_id, 0, "fewer close-ups", pace="faster")
    assert queued["revision"] == dict(
        chapter=0, version=1, state="queued",
        note="fewer close-ups Faster cutting: more and shorter shots, a cut on about every beat.")
    assert jobs.status(job_id)["revisions"][0]["state"] == "queued"
    fake.finish.set()
    status = wait_done(jobs, job_id)
    assert [r["chapter"] for r in fake.received] == [0]
    assert status["revisions"] == [dict(queued["revision"], state="done", status="planned")]
    saved = json.loads((Path(status["directory"]) / "song.revisions.json").read_text(encoding="utf-8"))
    assert saved["revisions"] == status["revisions"]


def test_a_correction_is_checked_before_it_is_queued(song_jobs):
    jobs, fake = song_jobs
    job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
    assert fake.planned.wait(5)
    with pytest.raises(ValueError, match="chapters 0-1"):
        jobs.revise_chapter(job_id, 2, "calmer")
    with pytest.raises(ValueError, match="note"):
        jobs.revise_chapter(job_id, 0, "   ")
    with pytest.raises(ValueError, match="Pace"):
        jobs.revise_chapter(job_id, 0, "calmer", pace="random")
    job = jobs._jobs[job_id]
    job.revisions_closed = True
    with pytest.raises(RuntimeError, match="being joined"):
        jobs.revise_chapter(job_id, 0, "calmer")


def test_a_correction_after_the_song_starts_a_follow_up_with_the_same_answers(song_jobs):
    jobs, fake = song_jobs
    job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
    assert fake.planned.wait(5)
    jobs.revise_chapter(job_id, 1, "end on the calm water")
    fake.finish.set()
    first = wait_done(jobs, job_id)
    assert first["state"] == "completed"
    followed = jobs.revise_chapter(job_id, 0, "more of the water fight")
    assert followed["job_id"] != job_id and followed["revision"]["version"] == 1
    status = wait_done(jobs, followed["job_id"])
    model, revisions = fake.models[1]
    # Same model name: every earlier answer, including the first correction, comes from the cache.
    assert model == fake.models[0][0]
    assert [(r["chapter"], r["note"], r["state"]) for r in revisions] == [
        (1, "end on the calm water", "queued"), (0, "more of the water fight", "queued")]
    assert [r["state"] for r in status["revisions"]] == ["done", "done"]


def test_a_resumed_song_redoes_the_corrections_of_the_unfinished_run(song_jobs, tmp_path):
    jobs, fake = song_jobs
    old = tmp_path / "output" / "mcp" / "old"
    old.mkdir(parents=True)
    request = dict(video=str((tmp_path / "v.mp4").resolve()), audio=str((tmp_path / "a.mp3").resolve()),
                   brief="Brief", catalog=str((tmp_path / ".clipflow-library" / "catalog.sqlite3").resolve()))
    (old / "song.request.json").write_text(json.dumps(dict(request, model="connected-agent-old")), encoding="utf-8")
    (old / "song.revisions.json").write_text(json.dumps(dict(revisions=[
        dict(chapter=1, note="calmer", version=1, state="running")])), encoding="utf-8")
    fake.finish.set()
    job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
    wait_done(jobs, job_id)
    model, revisions = fake.models[0]
    assert model == "connected-agent-old"
    assert revisions == [dict(chapter=1, note="calmer", version=1, state="queued")]


def test_the_user_can_bring_back_an_earlier_version(song):
    queue = Corrections(correction(0, "closer shots"), dict(correction(0, "Restore version 0", version=2), restore=0),
                        correction(0, "faster", version=3))
    ready = []
    result = run(song, chapter_workers=1, next_revision=queue, revision_finished=queue.finished.append,
                 chapter_ready=ready.append)
    # The restore asks nothing; the next correction starts again from the first version's notes.
    assert themes(song) == ["Purpose 0", "Purpose 0\nUser correction: closer shots",
                            "Purpose 0\nUser correction: faster", "Purpose 1", "Purpose 2"]
    restored = [c for c in ready if c.get("restored")]
    assert [(c["index"], c["version"]) for c in restored] == [(0, 0)]
    assert [f["state"] for f in queue.finished] == ["done", "done", "done"]
    assert result["chapters"][0]["version"] == 3


def test_restoring_a_missing_version_fails_without_stopping_the_song(song):
    queue = Corrections(dict(correction(0, "Restore version 4"), restore=4))
    result = run(song, chapter_workers=1, next_revision=queue, revision_finished=queue.finished.append)
    assert queue.finished[0]["state"] == "failed" and "no kept version 4" in queue.finished[0]["reason"]
    assert result["chapters"][0]["version"] == 0 and result["status"] == "completed"


def test_restore_is_checked_and_replayed_after_the_song(song_jobs):
    jobs, fake = song_jobs
    job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief")["job_id"]
    assert fake.planned.wait(5)
    with pytest.raises(ValueError, match=r"versions \[0\]"):
        jobs.revise_chapter(job_id, 0, restore_version=1)
    jobs.revise_chapter(job_id, 0, "closer shots")
    fake.finish.set()
    wait_done(jobs, job_id)
    followed = jobs.revise_chapter(job_id, 0, restore_version=0)
    assert followed["revision"]["restore"] == 0 and followed["revision"]["note"] == "Restore version 0"
    wait_done(jobs, followed["job_id"])
    assert [r.get("restore") for r in fake.models[1][1]] == [None, 0]


def long_map(song, name="long_map.json", summary="x" * 400):
    path = song.root / name
    path.write_text(json.dumps(dict(source_id="src", analysis_id="an", blocks_total=60,
                                    blocks=[dict(index=i, summary=summary) for i in range(60)])), encoding="utf-8")
    return path


def test_a_short_source_plans_over_blocks_without_episodes(song):
    result = run(song, block_maps=[long_map(song, summary="short")])
    assert song.episode_plans == [None] and result["episode_map"] is None


def test_a_long_source_groups_episodes_once_and_plans_over_them(song, monkeypatch):
    from clipflow.application.editing import episode_map

    grouped = []

    def map_episodes(block_map, catalog_path, provider, output_dir):
        grouped.append(block_map)
        path = Path(output_dir) / "episode_map.json"
        path.write_text("{}", encoding="utf-8")
        return dict(output=str(path))

    monkeypatch.setattr(episode_map, "map_episodes", map_episodes)
    result = run(song, block_maps=[long_map(song)])
    assert len(grouped) == 1 and song.episode_plans == [Path(result["episode_map"])]


def test_an_episode_map_of_the_same_block_map_is_reused(song):
    from clipflow.application.editing.job import _digest
    from clipflow.application.editing.song import find_episode_map

    block_map = long_map(song)
    ready = song.root / "ready_episodes.json"
    ready.write_text(json.dumps(dict(block_map_sha256=_digest(block_map), episodes=[{}])), encoding="utf-8")
    other = song.root / "other_episodes.json"
    other.write_text(json.dumps(dict(block_map_sha256="old", episodes=[{}])), encoding="utf-8")
    assert find_episode_map([other, ready], block_map) == ready
    result = run(song, block_maps=[block_map], episode_maps=[other, ready])
    assert song.episode_plans == [ready] and result["episode_map"] == str(ready)


def test_normal_is_the_default_and_an_explicit_knob_wins_over_its_preset():
    from clipflow.application.editing.song import song_settings

    assert song_settings() == dict(chapter_workers=3, plan_attempts=2, trust_outline=False)
    assert song_settings("fast", plan_attempts=3) == dict(chapter_workers=3, plan_attempts=3, trust_outline=True)
    for bad in (dict(quality="draft"), dict(chapter_workers=0), dict(plan_attempts=4), dict(plan_attempts=True)):
        with pytest.raises(ValueError):
            song_settings(**bad)


def test_each_chapter_tries_as_many_plans_as_its_quality_allows(song, monkeypatch):
    from clipflow.application import generate

    seen, original = [], generate.generate_edit
    monkeypatch.setattr(generate, "generate_edit",
                        lambda *a, **kw: seen.append((kw["plan_attempts"], kw["trust_outline"],
                                                      "face is talking" in kw["theme"],
                                                      "spare shots" in kw["theme"])) or original(*a, **kw))
    run(song, quality="fast")
    # Fast music chapters skip the image check that flags talking faces, so the outline is told to avoid them;
    # live 0c9d: one cited shot per need left no slack, so the outline is asked for spare shots too.
    assert seen == [(1, True, True, True)] * 3


def test_an_unknown_quality_is_refused_before_any_work(song_jobs):
    jobs, fake = song_jobs
    with pytest.raises(ValueError, match="quality"):
        jobs.start_song_edit("v.mp4", "a.mp3", "Brief", quality="best")
    with pytest.raises(ValueError, match="plan_attempts"):
        jobs.start_song_edit("v.mp4", "a.mp3", "Brief", plan_attempts=9)
    assert fake.models == []


def test_a_follow_up_correction_keeps_the_voice_and_quality_of_the_song(song_jobs):
    jobs, fake = song_jobs
    job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief", dialogue=True, voice_budget_seconds=30.0,
                                  quality="fast", chapter_workers=1)["job_id"]
    assert fake.planned.wait(5)
    fake.finish.set()
    assert wait_done(jobs, job_id)["state"] == "completed"
    followed = jobs.revise_chapter(job_id, 0, "more of the water fight")["job_id"]
    wait_done(jobs, followed)
    job = jobs._jobs[followed]
    assert (job.dialogue_enabled, job.voice_budget_seconds) == (True, 30.0)
    assert job.song_settings == dict(quality="fast", chapter_workers=1)


def test_a_song_window_is_cut_from_the_liveliest_part_unless_a_start_is_given(tmp_path, monkeypatch):
    import subprocess

    from clipflow.application.editing import song as song_module, timing

    tone = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=5", str(tone)], check=True)
    starts = []
    monkeypatch.setattr(timing, "analyze_music_with_activity", lambda path, target_window: SimpleNamespace(
        music=SimpleNamespace(best_start=1.0, duration=5.0)))
    original = subprocess.run
    monkeypatch.setattr(song_module.subprocess, "run",
                        lambda cmd, **kw: starts.append(cmd[cmd.index("-ss") + 1]) or original(cmd, **kw))
    cut = song_module.song_window(tone, tmp_path, 3.0)
    length = original(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(cut)],
                      capture_output=True, text=True, check=True).stdout
    assert abs(float(length) - 3.0) < 0.05
    song_module.song_window(tone, tmp_path, 3.0, music_start=2.0)
    assert starts == ["1.0", "2.0"]
    with pytest.raises(ValueError, match="within"):
        song_module.song_window(tone, tmp_path, 3.0, music_start=3.0)


def test_a_short_song_edits_only_its_window(song, monkeypatch):
    from clipflow.application.editing import song as song_module
    from clipflow.application import generate

    windows, audios, original = [], [], generate.generate_edit

    def window(audio, output, duration, music_start=None):
        windows.append((duration, music_start))
        return Path(output) / "song.wav"

    monkeypatch.setattr(song_module, "song_window", window)
    monkeypatch.setattr(generate, "generate_edit", lambda v, a, o, **kw: audios.append(Path(a).name) or original(v, a, o, **kw))
    run(song, duration=20.0, music_start=5.0)
    assert windows == [(20.0, 5.0)] and set(audios) == {"song.wav"}


def test_a_song_window_is_checked_and_kept_with_the_job(song_jobs):
    jobs, fake = song_jobs
    with pytest.raises(ValueError, match="duration"):
        jobs.start_song_edit("v.mp4", "a.mp3", "Brief", duration=3)
    with pytest.raises(ValueError, match="music_start"):
        jobs.start_song_edit("v.mp4", "a.mp3", "Brief", music_start=4.0)
    job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief", duration=20.0)["job_id"]
    assert jobs._jobs[job_id].song_settings == dict(duration=20.0)


def test_the_rendered_song_gets_its_source_effects_and_a_failure_keeps_it(song, monkeypatch):
    import clipflow.application.editing.effects as effects_module

    result = run(song)
    assert song.effects == [("song.mp4", "separator")] and result["status"] == "completed"

    def broken(plan, song_path, work, separator):
        raise RuntimeError("BandIt weights not found")

    monkeypatch.setattr(effects_module, "add_source_effects", broken)
    result = run(song)
    assert result["status"] == "completed" and result["source_effects"] is None
    assert Path(result["preview"]).read_bytes() == b"mp4"
