"""Check offline and opt-in online sound searches without network access."""

import asyncio
import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from clipflow.core.workspace import Workspace
from clipflow.sound.sfx import registry as providers
from clipflow.sound.sfx.registry import LocalSFX, default_libraries, search_online


def test_online_search_routes_one_explicit_provider_and_keeps_local_search_offline(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.agent.mcp.server import create_server
    from clipflow.picture.overlays import pixabay

    ws = Workspace(tmp_path)
    server = create_server(ws)
    seen = []
    monkeypatch.setattr("clipflow.setup.api_keys.refresh", dict)
    monkeypatch.setattr(pixabay, "search_online", lambda *args: seen.append(args) or {"results": []})
    monkeypatch.setattr(providers, "search_online", lambda *args: seen.append(args) or {"results": []})

    def search(tool, **options):
        return asyncio.run(server.call_tool(tool, dict(action="search", options=dict(query="wind", **options))))

    search("search_online", provider="pixabay")
    search("search_online", provider="openverse")
    search("search_online", provider="freesound", page=2, limit=3)
    with pytest.raises(ToolError):
        search("prepare_audio", provider="pixabay")
    with pytest.raises(ToolError):
        search("search_online")
    with pytest.raises(ToolError):
        search("search_online", provider="local")
    assert seen == [(ws, "pixabay", "wind", 1, 5), ("openverse", "wind", 1, 10), ("freesound", "wind", 2, 3)]


def test_project_folder_leads_the_shared_library(tmp_path, monkeypatch, choose_project_folder):
    data = tmp_path / "data"
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(data))
    root = tmp_path / "edit"
    sound = data / "sfxs" / "Hits" / "click.wav"
    for path in (sound, root / "sfxs" / "click.wav", data / "private.wav", sound.with_suffix(".txt")):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    ws = Workspace(root)

    def clicks():
        return [path for lib in default_libraries(ws) for path in lib.paths()]

    found = clicks()
    assert found == ["shared:sfx/Hits/click.wav"]  # A workspace folder is not picked up on its own.
    mine = tmp_path / "My SFX"
    mine.mkdir()
    (mine / "click.wav").touch()
    folder = choose_project_folder(mine)
    found = clicks()
    assert found == [folder + "/click.wav", "shared:sfx/Hits/click.wav"]
    for ref in (folder + "/../data/private.wav", "project:00000000/click.wav/x", str(mine / "click.wav")):
        with pytest.raises(ValueError):
            ws.sound_effect(ref)
    # Existing edits keep their sound when the chosen folder changes or moves.
    choose_project_folder(root)
    assert ws.sound_effect(found[0]) == mine / "click.wav"
    choose_project_folder(mine.rename(tmp_path / "Moved"))
    assert ws.sound_effect(found[0]) == tmp_path / "Moved/click.wav"
    choose_project_folder(None)
    assert not list(root.glob("over*")) and len(clicks()) == 1
    paths = LocalSFX(ws, ["shared:sfx", "shared:sfx/Hits"]).paths()
    assert paths == ["shared:sfx/Hits/click.wav"]
    assert ws.sound_effect(paths[0]) == sound
    for ref in ("shared:sfx/../private.wav", "shared:sfx/Hits/click.txt", str(sound)):
        with pytest.raises(ValueError):
            ws.sound_effect(ref)
    with pytest.raises((ValueError, OSError)):
        ws.audio(paths[0])
    monkeypatch.delenv("CLIPFLOW_DATA_DIR")
    with pytest.raises(ValueError, match="unavailable"):
        LocalSFX(ws, ["shared:sfx"]).paths()



def test_local_library(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    monkeypatch.setattr(providers, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    for name in ["sfxs/Whoosh/Deep.WAV", "sfxs/Whoosh/Deep.txt", "pack/Deep Whoosh.ogg", "pack/.sfx-stage-1/temp.wav"]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    with pytest.raises(ValueError, match="Settings"):
        default_libraries(ws)
    folders = ["sfxs", "sfxs/Whoosh", "pack"]
    paths = LocalSFX(ws, folders).paths()
    assert paths == ["pack/Deep Whoosh.ogg", "sfxs/Whoosh/Deep.WAV"]
    for invalid in [[".."], ["absent"], [], [""]]:
        with pytest.raises(ValueError):
            LocalSFX(ws, invalid).paths()


def test_online_metadata(monkeypatch):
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

    monkeypatch.setattr(providers, "urlopen", respond)
    result = search_online("openverse", "whoosh & hit", 1, 3)
    assert result["next_page"] == 2
    item, = result["results"]
    assert item["duration_ms"] == 490
    assert item["license_verified"] is False
    assert item["source_url"] == "https://example.org/1"


def test_invalid_requests_and_network_errors(monkeypatch):
    def offline(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(providers, "urlopen", offline)
    for query, page, limit in [(" ", 1, 1), ("wind", 0, 1), ("wind", 1, 11)]:
        with pytest.raises(ValueError):
            search_online("openverse", query, page, limit)
    with pytest.raises(RuntimeError, match="Openverse"):
        search_online("openverse", "wind", 1, 1)


def test_freesound_sends_its_key_only_in_a_header_and_keeps_licences(monkeypatch):
    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)
    monkeypatch.setattr(providers, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    with pytest.raises(ValueError, match="API key"):
        search_online("freesound", "rain", 1, 2)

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

    monkeypatch.setattr(providers, "urlopen", respond)
    result = search_online("freesound", "rain", 1, 2)
    assert [(r["title"], r["license"], r["duration_ms"]) for r in result["results"]] == [
        ("Rain on tin", "cc-by", 2500), ("Drops", "cc0", 1000)]
    assert result["next_page"] == 2 and result["results"][0]["creator"] == "someone"
    assert "fs-secret" not in seen[0].full_url and seen[0].get_header("Authorization") == "Token fs-secret-1234"

    def broken(request, timeout):
        raise OSError("401 for fs-secret-1234")

    monkeypatch.setattr(providers, "urlopen", broken)
    with pytest.raises(RuntimeError) as error:
        search_online("freesound", "rain", 1, 2)
    assert "fs-secret" not in str(error.value) and error.value.__cause__ is None


def test_only_named_libraries_are_searched():
    with pytest.raises(ValueError, match="Unknown"):
        search_online("studio", "wind", 1, 1)
