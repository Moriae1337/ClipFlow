"""Durable batch jobs run real media stages and survive connected-agent pauses."""

import json
import time
from pathlib import Path

import pytest

from tests.e2e.test_library_first_cut import library as library


@pytest.fixture
def batch_media(library):
    root, _, audio, add = library
    folder = root / "videos"
    folder.mkdir()
    for name, color in [("red.mp4", (0, 0, 240)), ("blue.mp4", (240, 0, 0))]:
        path, _ = add(name, color, ["color panel"])
        path.rename(folder / name)
    return root, folder, audio


def make_jobs(root):
    from clipflow.application.batch.jobs import BatchJobs
    from clipflow.application.mcp.workspace import Workspace

    return BatchJobs(Workspace(root))


def wait_state(jobs, job_id, states, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = jobs.status(job_id, wait_seconds=0.1)
        if status["state"] in states:
            return status
        time.sleep(0.01)
    raise AssertionError(jobs.status(job_id))


def answer(request):
    data = request["storyboard"]
    if request["kind"] == "descriptions":
        return json.dumps(
            {
                "descriptions": [
                    dict(
                        scene_id=c["scene_id"],
                        subject="color panel",
                        action="holds position",
                        final_visible_state="color panel",
                        action_completion="uncertain",
                        uncertainty="Synthetic test, no real model assessment",
                    )
                    for c in request["scene_cards"]
                ]
            }
        )
    if request["kind"] == "fusion":
        candidates = []
        for c in data["candidates"]:
            if not candidates or c["source_id"] != candidates[0]["source_id"]:
                candidates.append(c)
            if len(candidates) == 2:
                break
        return json.dumps(
            dict(
                context_id=data["context_id"],
                status="ready",
                summary="Offline synthetic test",
                clips=[
                    dict(
                        shot_id=c["shot_id"],
                        duration_seconds=data["target_duration_seconds"] / 2,
                        purpose="Show supplied panel",
                        transition_reason="Switch supplied source",
                    )
                    for c in candidates
                ],
            )
        )
    assert request["kind"] == "audit"
    return json.dumps(
        dict(
            audit_id=data["audit_id"],
            summary="Sparse synthetic test only",
            clips=[
                dict(clip_index=c["clip_index"], verdict="uncertain", reason="Synthetic sampled review")
                for c in data["clips"]
            ],
            transitions=[
                dict(cut_index=c["cut_index"], verdict="uncertain", reason="Synthetic sampled review")
                for c in data["transitions"]
            ],
        )
    )


def finish(jobs, job_id):
    seen = []
    for _ in range(20):
        status = wait_state(
            jobs, job_id, {"awaiting_model", "completed", "failed", "cancelled", "needs_input"}
        )
        if status["state"] != "awaiting_model":
            assert status["state"] == "completed", status
            return status, seen
        request = jobs.request(job_id)
        for item in request["scene_cards"]:
            card = jobs.card(job_id, request["request_id"], item["scene_id"])
            assert card.image_bytes[:2] == b"\xff\xd8"
        seen.append(request["request_id"])
        jobs.submit(job_id, request["request_id"], answer(request))
    raise AssertionError("Too many handoffs")


def start(jobs, folder, audio, **options):
    return jobs.start(
        str(folder), str(audio), queries=["color"], duration=2, workers=2, window_seconds=1, **options
    )["job_id"]


def test_real_batch_pipeline_renders_and_audits_without_external_models(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    try:
        job_id = start(jobs, folder, audio)
        status, requests = finish(jobs, job_id)
        assert len(requests) == 4 and len(set(requests)) == 4
        assert status["percent"] == 100 and status["accepted_automatically"] is False
        assert status["audit_verdict"] == "needs_review"
        assert Path(status["outputs"]["preview"]).is_file()
        assert Path(status["outputs"]["review"]).is_file()
        assert all(s["status"] == "done" for s in status["stages"])
        assert jobs.list_jobs()[0]["job_id"] == job_id
        assert jobs.resume(job_id)["state"] == "completed"
    finally:
        jobs.close()


def test_restart_keeps_pending_request_and_completed_index(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    job_id = start(jobs, folder, audio, render=False)
    wait_state(jobs, job_id, {"awaiting_model"})
    first = jobs.request(job_id)
    jobs.submit(job_id, first["request_id"], answer(first))
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        status = wait_state(jobs, job_id, {"awaiting_model", "failed"})
        if status["state"] == "failed":
            raise AssertionError(status)
        pending = jobs.request(job_id)
        if pending["request_id"] != first["request_id"]:
            break
        time.sleep(0.01)
    else:
        raise AssertionError("No second description request")
    card = jobs.card(job_id, pending["request_id"], 0).image_bytes
    jobs.close()
    recovered = make_jobs(root)
    try:
        assert recovered.request(job_id)["request_id"] == pending["request_id"]
        assert recovered.card(job_id, pending["request_id"], 0).image_bytes == card
        recovered.submit(job_id, pending["request_id"], answer(pending))
        status, _ = finish(recovered, job_id)
        stages = {s["name"]: s for s in status["stages"]}
        assert stages["index"]["attempts"] == 1
        assert stages["describe"]["attempts"] == 2
        assert status["model_requests"] == 4
    finally:
        recovered.close()


def test_cancel_pending_and_resume_preserves_request(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    try:
        job_id = start(jobs, folder, audio, render=False)
        wait_state(jobs, job_id, {"awaiting_model"})
        request = jobs.request(job_id)
        jobs.cancel(job_id)
        wait_state(jobs, job_id, {"cancelled"})
        jobs.resume(job_id)
        wait_state(jobs, job_id, {"awaiting_model"})
        assert jobs.request(job_id)["request_id"] == request["request_id"]
        status, _ = finish(jobs, job_id)
        assert status["stages"][0]["attempts"] == 1
    finally:
        jobs.close()


def test_invalid_or_stale_answers_do_not_advance(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    try:
        job_id = start(jobs, folder, audio, render=False)
        wait_state(jobs, job_id, {"awaiting_model"})
        request = jobs.request(job_id)
        for raw in ("{}", '{"descriptions":[]}', "x" * (256 * 1024 + 1)):
            with pytest.raises(ValueError):
                jobs.submit(job_id, request["request_id"], raw)
            assert jobs.request(job_id)["request_id"] == request["request_id"]
        with pytest.raises(ValueError):
            jobs.card(job_id, "stale", 0)
        jobs.submit(job_id, request["request_id"], answer(request))
        with pytest.raises(ValueError):
            jobs.submit(job_id, request["request_id"], answer(request))
        finish(jobs, job_id)
    finally:
        jobs.close()


def test_changed_source_cannot_complete_a_waiting_job(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    try:
        job_id = start(jobs, folder, audio, render=False)
        wait_state(jobs, job_id, {"awaiting_model"})
        request = jobs.request(job_id)
        with (folder / "red.mp4").open("ab") as stream:
            stream.write(b"changed")
        jobs.submit(job_id, request["request_id"], answer(request))
        status = wait_state(jobs, job_id, {"failed"})
        assert "changed" in status["error"].lower()
        assert "preview" not in status["outputs"]
    finally:
        jobs.close()


@pytest.mark.parametrize(
    "options",
    [
        {"workers": 0},
        {"window_seconds": 0},
        {"duration": float("nan")},
        {"max_model_requests": 0},
        {"render": 1},
        {"queries": []},
    ],
)
def test_invalid_options_create_no_batch_output(batch_media, options):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    try:
        kwargs = dict(queries=["color"], duration=2, workers=2, window_seconds=1)
        kwargs.update(options)
        with pytest.raises(ValueError):
            jobs.start(str(folder), str(audio), **kwargs)
        assert not list((root / "output/mcp").glob("batch_*"))
    finally:
        jobs.close()


def test_input_folder_cannot_contain_job_outputs(batch_media):
    root, _, audio = batch_media
    jobs = make_jobs(root)
    try:
        with pytest.raises(ValueError):
            jobs.start(str(root), str(audio), queries=["color"])
        with pytest.raises(ValueError):
            jobs.start(str(root.parent), str(audio), queries=["color"])
    finally:
        jobs.close()


def test_model_budget_can_be_increased_without_restarting_index(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    try:
        job_id = start(jobs, folder, audio, render=False, max_model_requests=1)
        wait_state(jobs, job_id, {"awaiting_model"})
        request = jobs.request(job_id)
        jobs.submit(job_id, request["request_id"], answer(request))
        status = wait_state(jobs, job_id, {"failed"})
        assert "budget" in status["error"].lower()
        jobs.resume(job_id, max_model_requests=8)
        status, _ = finish(jobs, job_id)
        assert status["model_requests"] == 4 and status["stages"][0]["attempts"] == 1
    finally:
        jobs.close()


def test_other_process_owner_cannot_reclaim_a_live_job(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    peer = make_jobs(root)
    try:
        job_id = start(jobs, folder, audio, render=False)
        wait_state(jobs, job_id, {"awaiting_model"})
        request = jobs.request(job_id)
        with pytest.raises(RuntimeError):
            peer.resume(job_id)
        assert jobs.request(job_id)["request_id"] == request["request_id"]
        finish(jobs, job_id)
    finally:
        peer.close()
        jobs.close()


def test_corrupt_pending_evidence_cannot_accept_an_answer(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    try:
        job_id = start(jobs, folder, audio, render=False)
        status = wait_state(jobs, job_id, {"awaiting_model"})
        request = jobs.request(job_id)
        path = Path(status["directory"]) / "request-assets" / request["scene_cards"][0]["image"]
        path.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="evidence"):
            jobs.submit(job_id, request["request_id"], answer(request))
        assert jobs.request(job_id)["request_id"] == request["request_id"]
    finally:
        jobs.close()


def test_pending_request_integrity_is_verified(batch_media):
    import sqlite3

    root, folder, audio = batch_media
    jobs = make_jobs(root)
    try:
        job_id = start(jobs, folder, audio, render=False)
        status = wait_state(jobs, job_id, {"awaiting_model"})
        with sqlite3.connect(Path(status["directory"]) / "batch.sqlite3") as db:
            request_id, payload = db.execute(
                "SELECT request_id,payload FROM requests WHERE status='pending'"
            ).fetchone()
            data = json.loads(payload)
            data["system_prompt"] = "changed"
            db.execute("UPDATE requests SET payload=? WHERE request_id=?", (json.dumps(data), request_id))
        with pytest.raises(ValueError, match="integrity"):
            jobs.request(job_id)
    finally:
        jobs.close()


def test_batch_and_existing_edit_jobs_share_one_native_gate(batch_media):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    root, folder, audio = batch_media
    owner = EditJobs(Workspace(root))
    try:
        job_id = start(owner.batches, folder, audio, render=False)
        wait_state(owner.batches, job_id, {"awaiting_model"})
        with pytest.raises(RuntimeError, match=f"job_id={job_id}, job_type=batch"):
            owner.start_edit([str(folder / "red.mp4")], str(audio), duration=2)
    finally:
        owner.close()


def test_hard_process_exit_recovers_durable_pending_request(batch_media):
    import subprocess
    import sys

    root, folder, audio = batch_media
    code = """import sys,time
from clipflow.application.batch.jobs import BatchJobs
from clipflow.application.mcp.workspace import Workspace
from pathlib import Path
jobs=BatchJobs(Workspace(Path(sys.argv[1])))
job=jobs.start(sys.argv[2],sys.argv[3],queries=['color'],duration=2,workers=2,window_seconds=1,render=False)
print(job['job_id'],flush=True)
while True:time.sleep(1)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(root), str(folder), str(audio)], stdout=subprocess.PIPE, text=True
    )
    recovered = make_jobs(root)
    try:
        job_id = process.stdout.readline().strip()
        wait_state(recovered, job_id, {"awaiting_model"})
        request = recovered.request(job_id)
        process.kill()
        process.wait(timeout=10)
        recovered.resume(job_id)
        wait_state(recovered, job_id, {"awaiting_model"})
        assert recovered.request(job_id)["request_id"] == request["request_id"]
        status, _ = finish(recovered, job_id)
        assert status["stages"][0]["attempts"] == 1
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        recovered.close()


def test_completed_checkpoint_result_must_match_hashed_summary(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    job_id = start(jobs, folder, audio, render=False)
    wait_state(jobs, job_id, {"awaiting_model"})
    jobs.close()
    store = jobs._store(job_id)
    with store.db(write=True) as db:
        result = json.loads(db.execute("SELECT result FROM stages WHERE name='index'").fetchone()[0])
        result["files"] = []
        db.execute("UPDATE stages SET result=? WHERE name='index'", (json.dumps(result),))
    with pytest.raises(ValueError, match="checkpoint"):
        jobs._validate_completed(store)


def test_changed_plan_is_rejected_before_renderer_reads_it(batch_media, monkeypatch):
    import clipflow.rendering

    root, folder, audio = batch_media
    jobs = make_jobs(root)
    original = jobs._run_stage
    rendered = []
    monkeypatch.setattr(clipflow.rendering, "render_preview", lambda *a, **k: rendered.append(a))

    def altered(name, job_id, store, cfg, work):
        if name == "render":
            stage = next(s for s in store.snapshot()["stages"] if s["name"] == "plan")
            path = Path(stage["result"]["plan"])
            data = json.loads(path.read_text())
            data["music_path"] = "/tmp/not-a-batch-input.wav"
            path.write_text(json.dumps(data))
        return original(name, job_id, store, cfg, work)

    jobs._run_stage = altered
    try:
        job_id = start(jobs, folder, audio)
        for _ in range(8):
            status = wait_state(jobs, job_id, {"awaiting_model", "failed"})
            if status["state"] == "failed":
                break
            request = jobs.request(job_id)
            jobs.submit(job_id, request["request_id"], answer(request))
        assert status["state"] == "failed"
        assert rendered == [], "Changed plan reached native renderer"
        assert "artifact" in status["error"] or "input" in status["error"]
    finally:
        jobs.close()


def test_fusion_and_audit_context_errors_remain_pending(batch_media):
    root, folder, audio = batch_media
    jobs = make_jobs(root)
    rejected = []
    try:
        job_id = start(jobs, folder, audio, render=False)
        for _ in range(8):
            status = wait_state(jobs, job_id, {"awaiting_model", "completed", "failed"})
            if status["state"] == "completed":
                break
            assert status["state"] == "awaiting_model", status
            request = jobs.request(job_id)
            valid = answer(request)
            if request["kind"] in {"fusion", "audit"}:
                bad = json.loads(valid)
                bad["context_id" if request["kind"] == "fusion" else "audit_id"] = "wrong-context"
                with pytest.raises(ValueError):
                    jobs.submit(job_id, request["request_id"], json.dumps(bad))
                assert jobs.request(job_id)["request_id"] == request["request_id"]
                rejected.append(request["kind"])
            jobs.submit(job_id, request["request_id"], valid)
        assert status["state"] == "completed" and rejected == ["fusion", "audit"]
    finally:
        jobs.close()


def test_cancel_at_final_publication_keeps_completed_work(batch_media):
    from threading import Event

    root, folder, audio = batch_media
    jobs = make_jobs(root)
    original = jobs._run_stage
    entered, release = Event(), Event()

    def paused(name, *args):
        result = original(name, *args)
        if name == "finish":
            entered.set()
            assert release.wait(20)
        return result

    jobs._run_stage = paused
    try:
        job_id = start(jobs, folder, audio, render=False)
        while not entered.is_set():
            status = jobs.status(job_id, wait_seconds=0.1)
            assert status["state"] not in {"failed", "completed"}, status
            if status["state"] == "awaiting_model":
                request = jobs.request(job_id)
                jobs.submit(job_id, request["request_id"], answer(request))
        jobs.cancel(job_id)
        release.set()
        cancelled = wait_state(jobs, job_id, {"cancelled"})
        assert cancelled["outputs"] == {}
        assert cancelled["stages"][-1]["status"] != "done"
        jobs._run_stage = original
        jobs.resume(job_id)
        completed, requests = finish(jobs, job_id)
        assert requests == []
        assert [s["attempts"] for s in completed["stages"]] == [1, 1, 1, 1, 1, 2]
    finally:
        release.set()
        jobs.close()
