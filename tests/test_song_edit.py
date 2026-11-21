"""Whole-song edits run chapters in music order, keep drafts and stop with the chapter that failed."""

import json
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
    from clipflow.application.editing import block_map, join, map_outline
    from clipflow.application import generate
    from clipflow.application.sources import indexing
    import clipflow.catalog as catalog
    import clipflow.rendering as rendering
    from clipflow.contracts import plan as plan_module

    calls, statuses, joined = [], {}, []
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
    monkeypatch.setattr(map_outline, "outline_map",
                        lambda block_map, audio, db, brief, provider, output_dir: outline(Path(output_dir)))

    def generate_edit(video, audio, output, **kw):
        calls.append((kw["music_start"], kw["duration"], kw["theme"], Path(kw["block_selection_path"]).name))
        status = statuses.get(len(calls) - 1, "planned")
        plan = Path(output).with_suffix(".edit_plan.json")
        plan.write_text(json.dumps(dict(start=kw["music_start"])), encoding="utf-8")
        review = [dict(part_index=0, verdict="rejected")] if status == "draft_needs_review" else []
        return dict(status=status, plan=str(plan), **(dict(review=review) if review else {}))

    monkeypatch.setattr(generate, "generate_edit", generate_edit)
    monkeypatch.setattr(plan_module.EditPlan, "model_validate_json",
                        classmethod(lambda cls, text: SimpleNamespace(
                            start=json.loads(text)["start"], model_dump=lambda mode: json.loads(text))))
    monkeypatch.setattr(join, "join_edit_plans", lambda plans: joined.append([p.start for p in plans]) or plans[0])
    monkeypatch.setattr(rendering, "render_preview", lambda plan, path: (Path(path).write_bytes(b"mp4"), path)[1])
    (tmp_path / "catalog.sqlite3").write_bytes(b"")
    return SimpleNamespace(calls=calls, statuses=statuses, joined=joined, root=tmp_path)


def run(song, **kw):
    from clipflow.application.editing.song import make_song_edit

    out = song.root / "run"
    out.mkdir(exist_ok=True)
    return make_song_edit(song.root / "v.mp4", song.root / "a.mp3", out, catalog_path=song.root / "catalog.sqlite3",
                          brief="Brief", provider=object(), **kw)


def test_chapters_run_in_music_order_then_join_and_render(song):
    result = run(song)
    assert song.calls[0] == "map"
    assert song.calls[1:] == [(0.0, 20.0, "Purpose 0", "chapter-0.block_selection.json"),
                              (20.0, 25.0, "Purpose 1", "chapter-1.block_selection.json"),
                              (45.0, 30.0, "Purpose 2", "chapter-2.block_selection.json")]
    assert song.joined == [[0.0, 20.0, 45.0]]
    assert result["status"] == "completed" and Path(result["preview"]).read_bytes() == b"mp4"
    assert json.loads(Path(result["plan"]).read_text(encoding="utf-8")) == dict(start=0.0)


def test_draft_chapters_are_kept_and_their_review_is_collected(song):
    song.statuses[2] = "draft_needs_review"  # calls[0] is the block map, so 2 is the second chapter
    result = run(song)
    assert result["status"] == "draft_needs_review"
    assert result["review"] == [dict(part_index=0, verdict="rejected", chapter_index=1)]
    assert [c["status"] for c in result["chapters"]] == ["planned", "draft_needs_review", "planned"]


def test_a_stopped_chapter_names_itself_and_nothing_is_joined(song):
    song.statuses[2] = "insufficient_capacity"
    with pytest.raises(ValueError, match="Chapter 2/3 stopped: insufficient_capacity"):
        run(song)
    assert len(song.calls) == 3 and song.joined == []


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
        def song(self, job, progress):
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
