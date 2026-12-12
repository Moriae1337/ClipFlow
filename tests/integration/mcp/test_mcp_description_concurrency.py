"""Independent MCP handoffs retain their evidence, budgets and lifecycle."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from clipflow.application import generate
from clipflow.application.mcp.bridge import ConnectedModel, EditCancelled
from clipflow.catalog import SourceCatalog
from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import CandidateSegment, SceneCard
from tests.integration.catalog.test_semantic_catalog_search import Encoder
from tests.integration.mcp.test_mcp_bridge import Answer
from tests.integration.mcp.test_mcp_jobs import FakeOperations, manager, until
from tests.integration.sources.test_source_descriptions import setup as setup

pytestmark = pytest.mark.core



def submit_seen(model, request_id, response):
    """Hand out every scene card of the request, as an agent viewing it would, then submit."""
    pending = model.pending(request_id)
    for card in (pending or {}).get("scene_cards", []):
        model.card(request_id, card["scene_id"])
    return model.submit(request_id, response)


def jobs_submit_seen(jobs, job_id, request_id, response):
    """Hand out every scene card of the request, as an agent viewing it would, then submit."""
    for card in jobs.request(job_id, request_id).get("scene_cards", []):
        jobs.card(job_id, request_id, card["scene_id"])
    return jobs.submit(job_id, request_id, response)

def request(index):
    return ModelRequest("Choose", {"index": index}, [SceneCard(0, str(index).encode(), "image/jpeg")], Answer)


def wait_ids(bridge, count):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        ids = bridge.pending_ids()
        if len(ids) == count:
            return ids
        time.sleep(0.005)
    pytest.fail(f"Expected {count} pending handoffs, got {bridge.pending_ids()}")


def test_reverse_answers_keep_evidence_and_invalid_answers_isolated():
    bridge = ConnectedModel(timeout_seconds=3, max_pending=3)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(bridge.generate, request(i)) for i in range(3)]
        try:
            ids = wait_ids(bridge, 3)
            assert bridge.pending()["request_id"] == ids[0]
            for invalid in ('{}', '{"scene":NaN}', 'not json'):
                with pytest.raises(ValueError):
                    submit_seen(bridge, ids[1], invalid)
                assert bridge.pending_ids() == ids
            for key in reversed(ids):
                index = bridge.pending(key)["storyboard"]["index"]
                assert bridge.card(key, 0).image_bytes == str(index).encode()
                submit_seen(bridge, key, json.dumps({"scene": index}))
                with pytest.raises(ValueError):
                    submit_seen(bridge, key, json.dumps({"scene": index}))
                with pytest.raises(ValueError):
                    bridge.card(key, 0)
            assert [json.loads(f.result(timeout=2))["scene"] for f in futures] == [0, 1, 2]
            assert bridge.pending_ids() == []
        finally:
            bridge.cancel()


def test_cancellation_wakes_every_handoff_and_rejects_future_calls():
    bridge = ConnectedModel(timeout_seconds=3, max_pending=2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(bridge.generate, request(i)) for i in range(2)]
        try:
            wait_ids(bridge, 2)
        finally:
            bridge.cancel()
        for future in futures:
            with pytest.raises(EditCancelled):
                future.result(timeout=2)
    assert bridge.pending_ids() == []
    with pytest.raises(EditCancelled):
        bridge.generate(request(3))


def test_timeout_removes_only_its_own_handoff():
    bridge = ConnectedModel(timeout_seconds=0.3, max_pending=2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(bridge.generate, request(1))
        try:
            first_id = wait_ids(bridge, 1)[0]
            bridge.timeout_seconds = 3
            second = pool.submit(bridge.generate, request(2))
            ids = wait_ids(bridge, 2)
            second_id = next(key for key in ids if key != first_id)
            with pytest.raises(TimeoutError):
                first.result(timeout=2)
            assert bridge.pending_ids() == [second_id]
            submit_seen(bridge, second_id, '{"scene":2}')
            assert json.loads(second.result(timeout=2)) == {"scene": 2}
        finally:
            bridge.cancel()


def test_pending_and_lifetime_budgets_cannot_be_exceeded():
    bridge = ConnectedModel(timeout_seconds=3, max_pending=2, max_requests=2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(bridge.generate, request(i)) for i in range(2)]
        try:
            ids = wait_ids(bridge, 2)
            with pytest.raises(RuntimeError, match="limit"):
                bridge.generate(request(3))
            for key in ids:
                submit_seen(bridge, key, '{"scene":0}')
            for future in futures:
                future.result(timeout=2)
            with pytest.raises(RuntimeError, match="limit"):
                bridge.generate(request(4))
            assert bridge._requests_started == 2
        finally:
            bridge.cancel()


@pytest.mark.parametrize("workers", [0, 9, True, 1.5])
def test_invalid_pending_limits_are_rejected(workers):
    with pytest.raises(ValueError, match="Pending request limit"):
        ConnectedModel(max_pending=workers)


@pytest.mark.parametrize("options, expected", [({}, 4), ({"description_workers": 1}, 1)])
def test_jobs_retain_description_worker_configuration(tmp_path, options, expected):
    jobs = manager(tmp_path)
    try:
        started = jobs.start_edit(["source.mp4"], "music.wav", **options)
        assert started["description_workers"] == expected
        assert jobs._jobs[started["job_id"]].description_workers == expected
    finally:
        jobs.close()


@pytest.mark.parametrize("workers", [0, 9, True, 1.5])
def test_invalid_description_workers_fail_before_job_creation(tmp_path, workers):
    jobs = manager(tmp_path)
    try:
        with pytest.raises(ValueError, match="Description workers"):
            jobs.start_edit(["source.mp4"], "music.wav", description_workers=workers)
        assert not jobs._jobs
    finally:
        jobs.close()


def test_job_status_and_named_requests_support_two_waiting_calls(tmp_path):
    class ParallelOperations(FakeOperations):
        def generate(self, job, progress):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(job.model.generate, request(i)) for i in range(2)]
                return json.dumps([json.loads(f.result(timeout=5)) for f in futures])

    jobs = manager(tmp_path, ParallelOperations())
    try:
        started = jobs.start_edit(["source.mp4"], "music.wav", description_workers=2)
        job_id = started["job_id"]
        status = until(jobs, job_id, lambda s: len(s["pending_request_ids"]) == 2)
        assert status["pending_request_id"] == status["pending_request_ids"][0]
        for key in reversed(status["pending_request_ids"]):
            pending = jobs.request(job_id, key)
            index = pending["storyboard"]["index"]
            assert jobs.card(job_id, key, 0).image_bytes == str(index).encode()
            jobs_submit_seen(jobs, job_id, key, json.dumps({"scene": index}))
        done = until(jobs, job_id, lambda s: s["state"] == "completed")
        assert done["pending_request_ids"] == []
    finally:
        jobs.close()


def test_real_mcp_preparation_publishes_two_description_batches_before_any_answer(setup, monkeypatch, tmp_path):
    module, source, _ = setup
    database = tmp_path / "parallel.sqlite3"
    with SourceCatalog(database) as catalog:
        candidates = [
            CandidateSegment(asset_id="source", file_path=str(source), source_start=i * 2, source_end=i * 2 + 2)
            for i in range(17)
        ]
        catalog.import_source(source, candidates, analysis_version=module.SOURCE_ANALYSIS_VERSION)
    monkeypatch.setattr(generate, "LocalTextEncoder", Encoder)
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    audio = tmp_path / "music.wav"
    audio.write_bytes(b"audio")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        started = jobs.start_edit(
            [str(source)], str(audio), catalog_path=str(database), duration=4.5,
            max_model_requests=10, description_workers=2,
        )
        job_id = started["job_id"]
        status = until(jobs, job_id, lambda s: len(s["pending_request_ids"]) == 2)
        requests = [jobs.request(job_id, key) for key in status["pending_request_ids"]]
        assert all(r["response_schema"]["title"] == "SceneDescriptionBatch" for r in requests)
        assert sorted(len(r["scene_cards"]) for r in requests) == [2, 15]
        images = [jobs.card(job_id, r["request_id"], 0).image_bytes for r in requests]
        assert len(set(images)) == 2
        jobs.cancel(job_id)
        done = until(jobs, job_id, lambda s: s["state"] == "cancelled")
        assert done["pending_request_ids"] == []
    finally:
        jobs.close()
