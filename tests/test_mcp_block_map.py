"""MCP block maps: one connected request at a time, recorded and published as a job output."""

import json
import time

import pytest
from tests.test_block_map import ANSWER, indexed  # noqa: F401

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace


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
            jobs.submit(job_id, request["request_id"], ANSWER)
        status = wait(jobs, job_id, lambda s: s["state"] in ("completed", "failed"))
        assert status["state"] == "completed", status["error"]
        report = json.loads(open(status["outputs"]["block_map"], encoding="utf-8").read())
        assert [b["index"] for b in report["blocks"]] == [0, 2]
        assert len(list((tmp_path / status["directory"] / "model_requests").glob("*"))) >= 2
    finally:
        jobs.close()


@pytest.mark.parametrize("options", [dict(max_model_requests=0), dict(max_model_requests=101),
                                     dict(block_indexes=["1"]), dict(speech="yes")])
def test_invalid_block_map_options_fail_before_a_job_starts(indexed, tmp_path, options):  # noqa: F811
    source, database = indexed
    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError):
            jobs.start_block_map(source.name, catalog_path=database.name, **options)
    finally:
        jobs.close()
