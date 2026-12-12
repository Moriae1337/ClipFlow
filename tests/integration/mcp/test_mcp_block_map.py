"""MCP block maps: one connected request at a time, recorded and published as a job output."""

import json
import time

import pytest
from tests.integration.editing.test_block_map import ANSWER, indexed  # noqa: F401

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace



def submit_seen(jobs, job_id, request_id, response):
    """Hand out every scene card of the request, as an agent viewing it would, then submit."""
    for card in jobs.request(job_id, request_id).get("scene_cards", []):
        jobs.card(job_id, request_id, card["scene_id"])
    return jobs.submit(job_id, request_id, response)

def wait(jobs, job_id, condition, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status = jobs.status(job_id)
        if condition(status):
            return status
        time.sleep(0.02)
    raise AssertionError(f"Timed out: {jobs.status(job_id)}")


def test_block_map_job_publishes_requests_one_by_one_and_records_them(indexed, tmp_path):  # noqa: F811
    source, database = indexed
    jobs = EditJobs(Workspace(tmp_path))
    try:
        job_id = jobs.start_block_map(source.name, catalog_path=database.name, block_indexes=[0, 2],
                                      model="test-agent", speech=True)["job_id"]
        for _ in range(2):
            status = wait(jobs, job_id, lambda s: s["pending_request_ids"])
            assert len(status["pending_request_ids"]) == 1
            request = jobs.request(job_id)
            assert request["storyboard"]["stage"] == "block_summary"
            submit_seen(jobs, job_id, request["request_id"], ANSWER)
        status = wait(jobs, job_id, lambda s: s["state"] in ("completed", "failed"))
        assert status["state"] == "completed", status["error"]
        report = json.loads(open(status["outputs"]["block_map"], encoding="utf-8").read())
        assert [b["index"] for b in report["blocks"]] == [0, 2]
        assert len(list((tmp_path / status["directory"] / "model_requests").glob("*"))) >= 2
    finally:
        jobs.close()


def test_block_map_workers_publish_requests_together(indexed, tmp_path):  # noqa: F811
    source, database = indexed
    jobs = EditJobs(Workspace(tmp_path))
    try:
        job_id = jobs.start_block_map(source.name, catalog_path=database.name, block_indexes=[0, 1, 2],
                                      model="test-agent", workers=2)["job_id"]
        status = wait(jobs, job_id, lambda s: len(s["pending_request_ids"]) == 2)
        for request_id in status["pending_request_ids"]:
            submit_seen(jobs, job_id, request_id, ANSWER)
        status = wait(jobs, job_id, lambda s: s["pending_request_ids"] or s["state"] != "running")
        for request_id in status["pending_request_ids"]:
            submit_seen(jobs, job_id, request_id, ANSWER)
        status = wait(jobs, job_id, lambda s: s["state"] in ("completed", "failed"))
        assert status["state"] == "completed", status["error"]
        report = json.loads(open(status["outputs"]["block_map"], encoding="utf-8").read())
        assert [b["index"] for b in report["blocks"]] == [0, 1, 2]
    finally:
        jobs.close()


@pytest.mark.parametrize("options", [dict(max_model_requests=0), dict(max_model_requests=101),
                                     dict(block_indexes=["1"]), dict(speech="yes"), dict(workers=0),
                                     dict(workers=9)])
def test_invalid_block_map_options_fail_before_a_job_starts(indexed, tmp_path, options):  # noqa: F811
    source, database = indexed
    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError):
            jobs.start_block_map(source.name, catalog_path=database.name, **options)
    finally:
        jobs.close()


def test_block_selection_job_answers_one_request_and_publishes_the_selection(tmp_path):
    block_map = tmp_path / "block_map.json"
    block_map.write_text(json.dumps(dict(format=1, block_seconds=30.0, blocks=[
        dict(index=3, start=90, end=120, summary="fight", visible_events=["punch"])])), encoding="utf-8")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        job_id = jobs.start_block_selection("block_map.json", "a fight", model="test-agent", duration=10)["job_id"]
        wait(jobs, job_id, lambda s: s["pending_request_ids"])
        request = jobs.request(job_id)
        assert request["storyboard"]["stage"] == "block_selection"
        assert request["storyboard"]["min_source_seconds"] == 40
        submit_seen(jobs, job_id, request["request_id"], json.dumps(dict(
            status="ready", selected_block_indexes=[3], unmet_brief_parts=[], rationale="fight")))
        status = wait(jobs, job_id, lambda s: s["state"] in ("completed", "failed"))
        assert status["state"] == "completed", status["error"]
        report = json.loads(open(status["outputs"]["block_selection"], encoding="utf-8").read())
        assert [b["index"] for b in report["selected_blocks"]] == [3]
        assert report["enough_source"] is False and report["selected_source_seconds"] == 30
    finally:
        jobs.close()


@pytest.mark.parametrize("args", [("missing.json", "a fight", {}), ("block_map.json", " ", {}),
                                  ("block_map.json", "a fight", dict(duration=0)),
                                  ("block_map.json", "a fight", dict(duration=-1.0))])
def test_invalid_block_selection_options_fail_before_a_job_starts(tmp_path, args):
    (tmp_path / "block_map.json").write_text("{}", encoding="utf-8")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError):
            jobs.start_block_selection(args[0], args[1], **args[2])
    finally:
        jobs.close()


def test_block_descriptions_job_publishes_the_description_report(indexed, tmp_path, monkeypatch):  # noqa: F811
    source, database = indexed
    selection = tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")
    seen = {}
    monkeypatch.setattr("clipflow.application.editing.block_selection.describe_selected_blocks",
                        lambda video, catalog, chosen, provider: seen.update(chosen=chosen) or dict(ready=3))
    jobs = EditJobs(Workspace(tmp_path))
    try:
        job_id = jobs.start_block_descriptions(source.name, "selection.json", catalog_path=database.name)["job_id"]
        status = wait(jobs, job_id, lambda s: s["state"] in ("completed", "failed"))
        assert status["state"] == "completed", status["error"]
        assert json.loads(open(status["outputs"]["block_descriptions"], encoding="utf-8").read()) == dict(ready=3)
        assert seen["chosen"].name == "selection.json"
    finally:
        jobs.close()


@pytest.mark.parametrize("args", [("missing.json", {}), ("selection.json", dict(max_model_requests=0))])
def test_invalid_block_description_options_fail_before_a_job_starts(indexed, tmp_path, args):  # noqa: F811
    source, database = indexed
    (tmp_path / "selection.json").write_text("{}", encoding="utf-8")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError):
            jobs.start_block_descriptions(source.name, args[0], catalog_path=database.name, **args[1])
    finally:
        jobs.close()


def test_edit_job_passes_the_block_selection_to_generation(indexed, tmp_path, monkeypatch):  # noqa: F811
    source, database = indexed
    (tmp_path / "song.mp3").write_bytes(b"audio")
    (tmp_path / "selection.json").write_text("{}", encoding="utf-8")
    seen = {}

    def generate(*args, **kwargs):
        seen.update(kwargs)
        raise ValueError("stop after capture")

    monkeypatch.setattr("clipflow.application.mcp.operations.generate_edit", generate)
    jobs = EditJobs(Workspace(tmp_path))
    try:
        job_id = jobs.start_edit([source.name], "song.mp3", catalog_path=database.name,
                                 block_selection="selection.json", music_start=75.929)["job_id"]
        wait(jobs, job_id, lambda s: s["state"] in ("completed", "failed"))
        assert seen["block_selection_path"] == (tmp_path / "selection.json").resolve()
        assert seen["music_start"] == 75.929
    finally:
        jobs.close()


@pytest.mark.parametrize("options", [dict(block_selection="missing.json"),
                                     dict(block_selection="selection.json", dialogue=True),
                                     dict(music_start=-1.0), dict(music_start=float("nan")),
                                     dict(music_start=5.0, dialogue=True)])
def test_invalid_edit_block_selection_fails_before_a_job_starts(indexed, tmp_path, options):  # noqa: F811
    source, database = indexed
    (tmp_path / "song.mp3").write_bytes(b"audio")
    (tmp_path / "selection.json").write_text("{}", encoding="utf-8")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError):
            jobs.start_edit([source.name], "song.mp3", catalog_path=database.name, **options)
    finally:
        jobs.close()


def test_map_outline_job_answers_one_request_and_publishes_the_outline(indexed, tmp_path, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    from tests.integration.editing.test_block_map import FakeProvider
    from tests.integration.editing.test_map_outline import activity, answer, chapter

    from clipflow.application.editing import map_outline
    from clipflow.application.editing.block_map import map_source_blocks

    source, database = indexed
    map_source_blocks(source, database, provider=FakeProvider(ANSWER), output_path=tmp_path / "block_map.json")
    (tmp_path / "song.mp3").write_bytes(b"song")
    music = SimpleNamespace(duration=45.0, bpm=120.0, beats=[])
    monkeypatch.setattr(map_outline, "_analyze_music", lambda path: SimpleNamespace(music=music, activity=activity()))
    jobs = EditJobs(Workspace(tmp_path))
    try:
        job_id = jobs.start_map_outline("block_map.json", "song.mp3", "grey", catalog_path=database.name,
                                        model="test-agent")["job_id"]
        wait(jobs, job_id, lambda s: s["pending_request_ids"])
        request = jobs.request(job_id)
        assert request["storyboard"]["stage"] == "map_outline" and request["storyboard"]["chapter_count"] == 2
        submit_seen(jobs, job_id, request["request_id"], answer(chapter(22, [0]), chapter(45, [1, 2])))
        status = wait(jobs, job_id, lambda s: s["state"] in ("completed", "failed"))
        assert status["state"] == "completed", status["error"]
        report = json.loads(open(status["outputs"]["map_outline"], encoding="utf-8").read())
        assert [c["block_indexes"] for c in report["chapters"]] == [[0], [1, 2]]
        assert (tmp_path / status["directory"] / "chapter-1.block_selection.json").is_file()
    finally:
        jobs.close()


@pytest.mark.parametrize("args", [("missing.json", "song.mp3", "grey"), ("block_map.json", "song.mp3", " "),
                                  ("block_map.json", "missing.mp3", "grey")])
def test_invalid_map_outline_options_fail_before_a_job_starts(indexed, tmp_path, args):  # noqa: F811
    _, database = indexed
    (tmp_path / "block_map.json").write_text("{}", encoding="utf-8")
    (tmp_path / "song.mp3").write_bytes(b"song")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        # The workspace reports missing media as FileNotFoundError, as for start_edit.
        with pytest.raises((ValueError, FileNotFoundError)):
            jobs.start_map_outline(*args, catalog_path=database.name)
    finally:
        jobs.close()


def test_episode_map_job_answers_one_request_per_page_and_publishes_the_map(indexed, tmp_path):  # noqa: F811
    from tests.integration.editing.test_block_map import FakeProvider
    from tests.integration.editing.test_episode_map import episode, page

    from clipflow.application.editing.block_map import map_source_blocks

    source, database = indexed
    map_source_blocks(source, database, provider=FakeProvider(ANSWER), output_path=tmp_path / "block_map.json")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        job_id = jobs.start_episode_map("block_map.json", catalog_path=database.name, model="test-agent")["job_id"]
        wait(jobs, job_id, lambda s: s["pending_request_ids"])
        request = jobs.request(job_id)
        assert request["storyboard"]["stage"] == "episode_map"
        submit_seen(jobs, job_id, request["request_id"], page(episode(1), episode(2)))
        status = wait(jobs, job_id, lambda s: s["state"] in ("completed", "failed"))
        assert status["state"] == "completed", status["error"]
        report = json.loads(open(status["outputs"]["episode_map"], encoding="utf-8").read())
        assert [e["block_indexes"] for e in report["episodes"]] == [[0, 1], [2]]
    finally:
        jobs.close()


@pytest.mark.parametrize("content", [None, "{}", '{"blocks": []}'])
def test_invalid_episode_map_options_fail_before_a_job_starts(indexed, tmp_path, content):  # noqa: F811
    _, database = indexed
    if content is not None:
        (tmp_path / "block_map.json").write_text(content, encoding="utf-8")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError):
            jobs.start_episode_map("block_map.json", catalog_path=database.name)
    finally:
        jobs.close()
