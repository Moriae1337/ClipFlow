"""Image-only requests go to an API model; decisions stay with the connected agent."""

import json
import time

import pytest

from clipflow.application.mcp.routing import RoutedModel
from clipflow.contracts.inference import ModelRequest
from clipflow.scenes.models import SearchVerification


class Named:
    def __init__(self, name):
        self.name, self.model, self.seen = name, name + "-model", []

    def generate(self, request, repair_hint=None):
        self.seen.append(request.response_schema.__name__)
        return self.name


class AssemblyDecision:
    pass


def test_looking_requests_go_to_the_api_and_decisions_to_the_agent():
    agent, api = Named("agent"), Named("api")
    routed = RoutedModel(agent, api)
    assert routed.generate(ModelRequest("p", {}, [], SearchVerification)) == "api"
    assert routed.generate(ModelRequest("p", {}, [], AssemblyDecision)) == "agent"
    assert (routed.name, routed.model) == ("agent", "agent-model")
    assert routed.supports_concurrent_requests is True


def test_the_song_request_keeps_the_vision_provider_and_rejects_unknown_ones(tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "a.mp3").write_bytes(b"a")
    seen = {}

    class Operations:
        def song(self, job, progress, **kw):
            seen["vision"] = job.vision_provider
            return "plan", dict(plan="p.json", preview="song.mp4")

    jobs = EditJobs(Workspace(tmp_path), operations=Operations())
    try:
        with pytest.raises(ValueError, match="vision_provider"):
            jobs.start_song_edit("v.mp4", "a.mp3", "Brief", vision_provider="mistral")
        job_id = jobs.start_song_edit("v.mp4", "a.mp3", "Brief", vision_provider="gemini")["job_id"]
        deadline = time.monotonic() + 10
        while jobs.status(job_id)["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert seen["vision"] == "gemini"
        saved = json.loads((tmp_path / "output" / "mcp" / job_id / "song.request.json").read_text(encoding="utf-8"))
        assert saved["vision_provider"] == "gemini"
    finally:
        jobs.close()


def test_api_keys_are_read_from_the_workspace_env_without_overriding(tmp_path, monkeypatch):
    from clipflow import bootstrap

    (tmp_path / ".env").write_text("# keys\nGEMINI_API_KEY=from-file\nOPENAI_API_KEY=file\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "already")
    provider = bootstrap.create_vision_provider("gemini", tmp_path)
    import os

    assert provider.name == "gemini" and provider.api_key == "from-file"
    assert os.environ["OPENAI_API_KEY"] == "already"
