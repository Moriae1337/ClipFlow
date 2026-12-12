"""The AE panel reads jobs and sends corrections only through the authenticated loopback API."""

import json
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest
from tests.integration.mcp.test_mcp_jobs import complete, manager

from clipflow.application.mcp.panel_api import PanelControlServer, route

JOB = "a" * 32


class FakeJobs:
    def __init__(self, error=None):
        self.error, self.calls = error, []

    def list_jobs(self):
        return [{"job_id": JOB}]

    def status(self, job_id):
        if self.error:
            raise self.error
        return {"job_id": job_id, "state": "running"}

    def revise_chapter(self, job_id, chapter, **options):
        self.calls.append((job_id, chapter, options))
        if self.error:
            raise self.error
        return {"job_id": job_id, "revision": {"chapter": chapter}}


def test_route_maps_operations_and_errors():
    jobs = FakeJobs()
    assert route(jobs, "GET", "/jobs", {}) == (200, {"jobs": [{"job_id": JOB}]})
    assert route(jobs, "GET", f"/jobs/{JOB}", {})[1]["state"] == "running"
    code, _ = route(jobs, "POST", f"/jobs/{JOB}/revisions", {"chapter": 2, "note": "fewer close-ups", "pace": "faster"})
    assert code == 200
    assert jobs.calls == [(JOB, 2, {"note": "fewer close-ups", "pace": "faster", "restore_version": None})]
    assert route(jobs, "POST", "/jobs", {})[0] == 404
    assert route(jobs, "GET", "/jobs/../secret", {})[0] == 404
    assert route(jobs, "DELETE", f"/jobs/{JOB}", {})[0] == 404
    assert route(FakeJobs(ValueError("Unknown edit job")), "GET", f"/jobs/{JOB}", {}) == (
        400, {"error": "Unknown edit job"})
    assert route(FakeJobs(RuntimeError("being joined")), "POST", f"/jobs/{JOB}/revisions", {"chapter": 0})[0] == 409


def call(endpoint, path, body=None, token=None, headers=None):
    request = Request(
        f"http://127.0.0.1:{endpoint['port']}{path}",
        data=None if body is None else body,
        method="GET" if body is None else "POST",
        headers={**({"Authorization": f"Bearer {token or endpoint['token']}"}), **(headers or {})},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=3) as response:
            return response.status, json.loads(response.read())
    except HTTPError as error:
        return error.code, json.loads(error.read())


def test_server_requires_token_rejects_browsers_and_cleans_up(tmp_path):
    discovery = tmp_path / "panel.json"
    jobs = FakeJobs()
    with PanelControlServer(jobs, discovery):
        endpoint = json.loads(discovery.read_text())
        assert call(endpoint, "/jobs") == (200, {"jobs": [{"job_id": JOB}]})
        assert call(endpoint, "/jobs", token="wrong")[0] == 403
        assert call(endpoint, "/jobs", headers={"Origin": "http://evil.test"})[0] == 403
        assert call(endpoint, f"/jobs/{JOB}/revisions", b"x" * 20000)[0] == 413
        assert call(endpoint, f"/jobs/{JOB}/revisions", b"not json")[0] == 400
        body = json.dumps({"chapter": 1, "note": "більше бою"}).encode("utf-8")
        assert call(endpoint, f"/jobs/{JOB}/revisions", body)[0] == 200
        assert jobs.calls[-1][2]["note"] == "більше бою"
    assert not discovery.exists()


def test_list_jobs_is_newest_first(tmp_path):
    jobs = manager(tmp_path)
    try:
        first = complete(jobs)["job_id"]
        second = complete(jobs)["job_id"]
        listed = jobs.list_jobs()
        assert [job["job_id"] for job in listed] == [second, first]
        assert listed[0]["state"] == "completed"
    finally:
        jobs.close()
