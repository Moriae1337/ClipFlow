"""Check offline and opt-in online sound searches without network access."""

import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.effects.adapters import openverse


@pytest.fixture
def jobs(tmp_path):
    instance = EditJobs(Workspace(tmp_path))
    try:
        yield instance
    finally:
        instance.close()


def test_local_library(jobs, tmp_path, monkeypatch):
    monkeypatch.setattr(openverse, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    for name in ["sfxs/Whoosh/Deep.WAV", "sfxs/Whoosh/Deep.txt", "pack/Deep Whoosh.ogg"]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    assert jobs.search_sfx("", None, 1, 10)["results"][0]["path"] == "sfxs/Whoosh/Deep.WAV"
    folders = ["sfxs", "sfxs/Whoosh", "pack"]
    first = jobs.search_sfx("DEEP whoosh", folders, 1, 1)
    assert first["results"][0]["path"] == "pack/Deep Whoosh.ogg"
    assert first["next_page"] == 2
    second = jobs.search_sfx("deep whoosh", folders, 2, 1)
    assert second["results"][0]["path"] == "sfxs/Whoosh/Deep.WAV"
    assert second["next_page"] is None
    for invalid in [[".."], ["absent"], [], [""]]:
        with pytest.raises(ValueError):
            jobs.search_sfx("", invalid, 1, 10)


def test_online_metadata(jobs, monkeypatch):
    def respond(request, timeout):
        assert timeout == 8
        assert urlsplit(request.full_url).hostname == "api.openverse.org"
        assert parse_qs(urlsplit(request.full_url).query) == {
            "q": ["whoosh & hit"], "license": ["cc0"], "page": ["1"], "page_size": ["3"],
        }
        hit = {"id": "1", "title": "Deep", "license": "cc0", "duration": 490,
               "foreign_landing_url": "https://example.org/1"}
        items = [hit, dict(hit, license="by-nc"), dict(hit, category="music")]
        return io.BytesIO(json.dumps({"page_count": 2, "results": items}).encode())

    monkeypatch.setattr(openverse, "urlopen", respond)
    result = jobs.search_openverse_sfx("whoosh & hit", 1, 3)
    assert result["next_page"] == 2
    item, = result["results"]
    assert item["duration_ms"] == 490
    assert item["license_verified"] is False
    assert item["source_url"] == "https://example.org/1"


def test_invalid_requests_and_network_errors(jobs, monkeypatch):
    def offline(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(openverse, "urlopen", offline)
    for query, page, limit in [(" ", 1, 1), ("wind", 0, 1), ("wind", 1, 11)]:
        with pytest.raises(ValueError):
            jobs.search_openverse_sfx(query, page, limit)
    with pytest.raises(RuntimeError, match="Openverse"):
        jobs.search_openverse_sfx("wind", 1, 1)
