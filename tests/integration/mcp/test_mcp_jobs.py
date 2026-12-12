"""Background edits remain responsive and publish only uncancelled results."""

from pathlib import Path
from threading import Event
import time

import pytest
from pydantic import BaseModel
from tests.integration.mcp.test_ae_bridge import panel as panel  # Expose the shared fixture to pytest.

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import SceneCard


class Choice(BaseModel):
    scene: int


class FakeOperations:
    def __init__(self):
        self.block = None
        self.entered = Event()
        self.fail_render = False

    def generate(self, job, progress):
        progress(10, "Analyzing")
        self.entered.set()
        if self.block is not None:
            assert self.block.wait(5)
        for hint in (None, "Repair editorial choice"):
            job.model.generate(ModelRequest("Choose", {"time": 4}, [SceneCard(2, b"image", "image/jpeg")], Choice), hint)
        return "validated edit"

    def publish(self, job, result):
        destination = job.directory / "edit.edit_plan.json"
        destination.write_text(result, encoding="utf-8")
        return {"plan": str(destination)}

    def render(self, job):
        self.entered.set()
        if self.block is not None:
            assert self.block.wait(5)
        if self.fail_render:
            raise RuntimeError("Encoder failed")
        staging = job.directory / "preview.pending.mp4"
        staging.write_bytes(b"rendered")
        return staging

    def inspect(self, job):
        staging = job.directory / "inspection.pending"
        staging.mkdir()
        (staging / "index.html").write_text("review", encoding="utf-8")
        return staging


def manager(tmp_path, operations=None):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "source.mp4").touch()
    (tmp_path / "music.wav").touch()
    return EditJobs(Workspace(tmp_path), operations=operations or FakeOperations())


def until(jobs, job_id, predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = jobs.status(job_id, wait_seconds=0.02)
        if status["state"] in {"completed", "failed", "cancelled"}:
            assert not status["active"], "A terminal result must release the operation slot atomically"
        if predicate(status):
            return status
    pytest.fail(f"Job did not reach expected state: {jobs.status(job_id)}")


@pytest.mark.parametrize("workers", [0, 9, True, 1.5])
def test_invalid_scene_workers_do_not_start_a_job(tmp_path, workers):
    jobs = manager(tmp_path)
    try:
        with pytest.raises(ValueError, match="Scene workers"):
            jobs.start_edit(["source.mp4"], "music.wav", scene_workers=workers)
        assert not jobs._jobs
    finally:
        jobs.close()


@pytest.mark.parametrize("options, expected", [({}, 4), ({"scene_workers": 1}, 1)])
def test_scene_workers_are_retained_in_job_and_status(tmp_path, options, expected):
    jobs = manager(tmp_path)
    try:
        started = jobs.start_edit(["source.mp4"], "music.wav", **options)
        assert started["scene_workers"] == expected
        assert jobs._jobs[started["job_id"]].scene_workers == expected
    finally:
        jobs.close()


def complete(jobs):
    job_id = jobs.start_edit(["source.mp4"], "music.wav", brief="Fight")['job_id']
    ids = []
    for _ in range(2):
        until(jobs, job_id, lambda status: status["state"] == "awaiting_model")
        pending = jobs.request(job_id)
        ids.append(pending["request_id"])
        assert jobs.card(job_id, pending["request_id"], 2).image_bytes == b"image"
        jobs.submit(job_id, pending["request_id"], '{"scene":2}')
    assert len(set(ids)) == 2
    return until(jobs, job_id, lambda status: status["state"] == "completed")


def test_list_jobs_reuses_status_for_pending_and_completed_jobs(tmp_path):
    jobs = manager(tmp_path)
    try:
        assert jobs.list_jobs() == []
        first = complete(jobs)
        second = jobs.start_edit(["source.mp4"], "music.wav")["job_id"]
        until(jobs, second, lambda status: status["state"] == "awaiting_model")
        pending, previous = jobs.list_jobs()
        assert pending["job_id"] == second
        assert pending["state"] == "awaiting_model" and pending["active"]
        assert pending["pending_request_id"] == jobs.status(second)["pending_request_id"]
        assert previous == first
    finally:
        jobs.close()


def test_edit_answer_render_and_inspection_cycle(tmp_path):
    jobs = manager(tmp_path)
    try:
        completed = complete(jobs)
        assert Path(completed["outputs"]["plan"]).read_text() == "validated edit"
        jobs.render(completed["job_id"])
        rendered = until(jobs, completed["job_id"], lambda status: status["operation_state"] == "completed")
        assert Path(rendered["outputs"]["preview"]).read_bytes() == b"rendered"
        jobs.inspect(completed["job_id"])
        inspected = until(jobs, completed["job_id"], lambda status: status["operation_state"] == "completed")
        assert Path(inspected["outputs"]["review"]).read_text() == "review"
    finally:
        jobs.close()


def test_ae_import_requires_completed_plan_and_reuses_receipt(panel, tmp_path):
    from clipflow.application.mcp.ae_bridge import AfterEffectsBridge

    jobs = manager(tmp_path)
    jobs._ae_bridge = AfterEffectsBridge(panel[0])
    try:
        started = jobs.start_edit(["source.mp4"], "music.wav")
        with pytest.raises(ValueError, match="completed"):
            jobs.import_to_ae(started["job_id"])
        jobs.cancel(started["job_id"])
        until(jobs, started["job_id"], lambda status: not status["active"])
        completed = complete(jobs)
        job_id = completed["job_id"]
        assert jobs.import_to_ae(job_id)["state"] == "pending"
        time.sleep(0.25)
        assert jobs.import_to_ae(job_id)["state"] == "completed"
        assert len(panel[1].read_text().splitlines()) == 1
    finally:
        jobs.close()


def test_cancelled_native_work_retains_slot_and_never_publishes(tmp_path):
    operations = FakeOperations()
    operations.block = Event()
    jobs = manager(tmp_path, operations)
    try:
        started = jobs.start_edit(["source.mp4"], "music.wav", brief="Fight")
        assert operations.entered.wait(2)
        jobs.cancel(started["job_id"])
        with pytest.raises(RuntimeError, match="still computing"):
            jobs.start_edit(["source.mp4"], "music.wav", brief="Other")
        operations.block.set()
        cancelled = until(jobs, started["job_id"], lambda status: status["state"] == "cancelled")
        assert cancelled["outputs"] == {}
        assert not list((tmp_path / "output").rglob("*.edit_plan.json"))
    finally:
        operations.block.set()
        jobs.close()


def test_a_new_start_replaces_an_edit_left_waiting_for_its_agent(tmp_path):
    jobs = manager(tmp_path, FakeOperations())
    try:
        first = jobs.start_edit(["source.mp4"], "music.wav", brief="Fight")["job_id"]
        until(jobs, first, lambda status: status["state"] == "awaiting_model")
        second = jobs.start_edit(["source.mp4"], "music.wav", brief="Other")["job_id"]
        assert jobs.status(first)["state"] == "cancelled"
        until(jobs, second, lambda status: status["state"] == "awaiting_model")
    finally:
        jobs.close()


def test_render_failure_and_cancellation_preserve_plan(tmp_path):
    operations = FakeOperations()
    jobs = manager(tmp_path, operations)
    try:
        completed = complete(jobs)
        job_id = completed["job_id"]
        operations.fail_render = True
        jobs.render(job_id)
        failed = until(jobs, job_id, lambda status: status["operation_state"] == "failed")
        assert failed["state"] == "completed"
        assert "Encoder failed" in failed["error"]
        assert Path(failed["outputs"]["plan"]).is_file()
        operations.fail_render = False
        operations.block = Event()
        operations.entered.clear()
        jobs.render(job_id)
        assert operations.entered.wait(2)
        jobs.cancel(job_id)
        operations.block.set()
        cancelled = until(jobs, job_id, lambda status: status["operation_state"] == "cancelled")
        assert cancelled["state"] == "completed"
        assert "preview" not in cancelled["outputs"]
    finally:
        if operations.block is not None:
            operations.block.set()
        jobs.close()


@pytest.mark.parametrize("duration", [0, float("nan"), float("inf")])
def test_invalid_settings_create_no_job_or_run_directory(tmp_path, duration):
    jobs = manager(tmp_path)
    try:
        with pytest.raises(ValueError):
            jobs.start_edit(["source.mp4"], "music.wav", brief="Fight", duration=duration)
        assert not (tmp_path / "output").exists()
        with pytest.raises(ValueError):
            jobs.status("unknown")
    finally:
        jobs.close()




def silent_wav(path, seconds):
    import wave

    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\0\0" * int(8000 * seconds))


def test_music_shorter_than_the_edit_fails_before_the_job_starts(tmp_path):
    jobs = manager(tmp_path)
    silent_wav(tmp_path / "music.wav", 10)
    try:
        with pytest.raises(ValueError, match="Music is 10.0 s, shorter than the requested 20 s"):
            jobs.start_edit(["source.mp4"], "music.wav", duration=20)
        assert not (tmp_path / "output" / "mcp").exists() or not any((tmp_path / "output" / "mcp").iterdir())
    finally:
        jobs.close()


@pytest.mark.parametrize(("dialogue", "duration", "expected"), [(False, 40, 16), (True, 15, 24), (True, 60, 40)])
def test_default_request_budget_grows_with_dialogue_length(tmp_path, monkeypatch, dialogue, duration, expected):
    jobs = manager(tmp_path)
    seen = {}
    monkeypatch.setattr(jobs, "_launch", lambda job, kind: seen.update(budget=job.max_model_requests))
    monkeypatch.setattr(jobs, "_snapshot", lambda job: {})
    try:
        jobs.start_edit(["source.mp4"], "music.wav", duration=duration, dialogue=dialogue)
        assert seen["budget"] == expected
    finally:
        jobs.close()
