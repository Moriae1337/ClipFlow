"""Check offline and opt-in online sound searches without network access."""

import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from clipflow.agent.jobs import EditJobs
from clipflow.core.workspace import Workspace
from clipflow.sound.sfx import registry as openverse
from clipflow.sound.sfx.registry import SFXRegistry


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    instance = EditJobs(Workspace(tmp_path))
    try:
        yield instance
    finally:
        instance.close()


def test_project_folder_leads_the_shared_library(tmp_path, monkeypatch, choose_project_folder):
    data = tmp_path / "data"
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(data))
    root = tmp_path / "edit"
    sound = data / "sfxs" / "Hits" / "click.wav"
    for path in (sound, root / "sfxs" / "click.wav", data / "private.wav", sound.with_suffix(".txt")):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    jobs = EditJobs(Workspace(root))
    try:
        found = [row["path"] for row in SFXRegistry(jobs.workspace).search("local", "click", 1, 5, folders=None)["results"]]
        assert found == ["shared:sfx/Hits/click.wav"]  # A workspace folder is not picked up on its own.
        mine = tmp_path / "My SFX"
        mine.mkdir()
        (mine / "click.wav").touch()
        folder = choose_project_folder(mine)
        found = [row["path"] for row in SFXRegistry(jobs.workspace).search("local", "click", 1, 5, folders=None)["results"]]
        assert found == [folder + "/click.wav", "shared:sfx/Hits/click.wav"]
        for ref in (folder + "/../data/private.wav", "project:00000000/click.wav/x", str(mine / "click.wav")):
            with pytest.raises(ValueError):
                jobs.workspace.sound_effect(ref)
        # An edit keeps its sound after another folder, or none, is chosen; a moved folder is found again.
        choose_project_folder(root)
        assert jobs.workspace.sound_effect(found[0]) == mine / "click.wav"
        choose_project_folder(mine.rename(tmp_path / "Moved"))
        assert jobs.workspace.sound_effect(found[0]) == tmp_path / "Moved/click.wav"
        choose_project_folder(None)
        assert not list(root.glob("over*")) and len(SFXRegistry(jobs.workspace).search("local", "click", 1, 5, folders=None)["results"]) == 1
        rows = SFXRegistry(jobs.workspace).search("local", "click", 1, 5, folders=["shared:sfx", "shared:sfx/Hits"])["results"]
        assert [row["path"] for row in rows] == ["shared:sfx/Hits/click.wav"]
        assert jobs.workspace.sound_effect(rows[0]["path"]) == sound
        for ref in ("shared:sfx/../private.wav", "shared:sfx/Hits/click.txt", str(sound)):
            with pytest.raises(ValueError):
                jobs.workspace.sound_effect(ref)
        with pytest.raises((ValueError, OSError)):
            jobs.workspace.audio(rows[0]["path"])
        monkeypatch.delenv("CLIPFLOW_DATA_DIR")
        with pytest.raises(ValueError, match="unavailable"):
            SFXRegistry(jobs.workspace).search("local", "", 1, 5, folders=["shared:sfx"])
    finally:
        jobs.close()


def test_local_library(jobs, tmp_path, monkeypatch):
    monkeypatch.setattr(openverse, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    for name in ["sfxs/Whoosh/Deep.WAV", "sfxs/Whoosh/Deep.txt", "pack/Deep Whoosh.ogg"]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    with pytest.raises(ValueError, match="Settings"):
        SFXRegistry(jobs.workspace).search("local", "", 1, 10, folders=None)
    folders = ["sfxs", "sfxs/Whoosh", "pack"]
    first = SFXRegistry(jobs.workspace).search("local", "DEEP whoosh", 1, 1, folders=folders)
    assert first["results"][0]["path"] == "pack/Deep Whoosh.ogg"
    assert first["next_page"] == 2
    second = SFXRegistry(jobs.workspace).search("local", "deep whoosh", 2, 1, folders=folders)
    assert second["results"][0]["path"] == "sfxs/Whoosh/Deep.WAV"
    assert second["next_page"] is None
    for invalid in [[".."], ["absent"], [], [""]]:
        with pytest.raises(ValueError):
            SFXRegistry(jobs.workspace).search("local", "", 1, 10, folders=invalid)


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
    result = SFXRegistry(jobs.workspace).search("openverse", "whoosh & hit", 1, 3)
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
            SFXRegistry(jobs.workspace).search("openverse", query, page, limit)
    with pytest.raises(RuntimeError, match="Openverse"):
        SFXRegistry(jobs.workspace).search("openverse", "wind", 1, 1)


def test_freesound_sends_its_key_only_in_a_header_and_keeps_licences(jobs, monkeypatch):
    import io

    from clipflow.sound.sfx import registry as freesound

    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)
    monkeypatch.setattr(freesound, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    registry = SFXRegistry(jobs.workspace)
    assert {p["name"]: p["status"] for p in registry.describe()["providers"]}["freesound"] == "missing_key"
    with pytest.raises(ValueError, match="API key"):
        registry.search("freesound", "rain", 1, 2)

    monkeypatch.setenv("FREESOUND_API_KEY", "fs-secret-1234")
    seen = []

    def respond(request, timeout):
        seen.append(request)
        body = {"next": "https://freesound.org/apiv2/search/text/?page=2", "results": [
            {"id": 7, "name": "Rain on tin", "username": "someone", "duration": 2.5,
             "license": "http://creativecommons.org/licenses/by/4.0/", "url": "https://freesound.org/s/7/"},
            {"id": 8, "name": "Drops", "username": "other", "duration": 1,
             "license": "http://creativecommons.org/publicdomain/zero/1.0/", "url": "https://freesound.org/s/8/"}]}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(freesound, "urlopen", respond)
    result = SFXRegistry(jobs.workspace).search("freesound", "rain", 1, 2)
    assert [(r["title"], r["license"], r["duration_ms"]) for r in result["results"]] == [
        ("Rain on tin", "cc-by", 2500), ("Drops", "cc0", 1000)]
    assert result["next_page"] == 2 and result["results"][0]["creator"] == "someone"
    assert "fs-secret" not in seen[0].full_url and seen[0].get_header("Authorization") == "Token fs-secret-1234"

    def broken(request, timeout):
        raise OSError("401 for fs-secret-1234")

    monkeypatch.setattr(freesound, "urlopen", broken)
    with pytest.raises(RuntimeError) as error:
        SFXRegistry(jobs.workspace).search("freesound", "rain", 1, 2)
    assert "fs-secret" not in str(error.value) and error.value.__cause__ is None


def test_only_named_libraries_are_searched(jobs):
    names = [row["name"] for row in SFXRegistry(jobs.workspace).describe()["providers"]]
    assert names == ["local", "openverse", "freesound"]
    with pytest.raises(ValueError, match="Unknown"):
        SFXRegistry(jobs.workspace).search("studio", "wind", 1, 1)
