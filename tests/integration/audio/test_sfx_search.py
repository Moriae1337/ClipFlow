"""Check offline and opt-in online sound searches without network access."""

import io
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.effects.adapters import openverse


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_SFX_CONFIG", raising=False)
    instance = EditJobs(Workspace(tmp_path))
    try:
        yield instance
    finally:
        instance.close()


def test_shared_sounds_are_explicit_and_scoped(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(data))
    monkeypatch.delenv("CLIPFLOW_SFX_CONFIG", raising=False)
    root = tmp_path / "edit"
    sound = data / "sfxs" / "Hits" / "click.wav"
    for path in (sound, root / "sfxs" / "click.wav", data / "private.wav", sound.with_suffix(".txt")):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    jobs = EditJobs(Workspace(root))
    try:
        assert jobs.search_sfx("click", None, 1, 5)["results"][0]["path"] == "sfxs/click.wav"
        rows = jobs.search_sfx("click", ["shared:sfx", "shared:sfx/Hits"], 1, 5)["results"]
        assert [row["path"] for row in rows] == ["shared:sfx/Hits/click.wav"]
        assert jobs.workspace.sound_effect(rows[0]["path"]) == sound
        for ref in ("shared:sfx/../private.wav", "shared:sfx/Hits/click.txt", str(sound)):
            with pytest.raises(ValueError):
                jobs.workspace.sound_effect(ref)
        with pytest.raises((ValueError, OSError)):
            jobs.workspace.audio(rows[0]["path"])
        monkeypatch.delenv("CLIPFLOW_DATA_DIR")
        with pytest.raises(ValueError, match="unavailable"):
            jobs.search_sfx("", ["shared:sfx"], 1, 5)
    finally:
        jobs.close()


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


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "sfx.toml"
    monkeypatch.setenv("CLIPFLOW_SFX_CONFIG", str(path))

    def write(text):
        path.write_text(text, encoding="utf-8")

    return write


def test_builtin_settings(jobs, tmp_path, config):
    config('[sfx.local]\nfolders=["my pack"]\n[sfx.openverse]\nenabled=false')
    folder = tmp_path / "my pack"
    folder.mkdir()
    (folder / "swish.wav").touch()
    assert jobs.search_sfx("swish", None, 1, 1)["results"][0]["path"] == "my pack/swish.wav"
    with pytest.raises(ValueError, match="disabled"):
        jobs.search_openverse_sfx("air", 1, 1)
    config("[sfx.local]\nenabled=false")
    with pytest.raises(ValueError, match="disabled"):
        jobs.search_sfx("", ["my pack"], 1, 1)


@pytest.mark.parametrize("bad", ["[sfx", "[sfx.local]\nplugin='bad'", "[sfx.demo]\napi_key='private'"])
def test_invalid_config(jobs, config, bad):
    config(bad)
    with pytest.raises(ValueError, match="CLIPFLOW_SFX_CONFIG") as exc:
        jobs.sfx_registry()
    assert "private" not in str(exc.value)


def test_status_and_explicit_activation(jobs, config, monkeypatch):
    from clipflow.application.mcp import sfx_registry

    config('[sfx.hidden]\nplugin="demo"\n[sfx.studio]\nplugin="demo"\nenabled=true\napi_key_env="DEMO_KEY"')
    monkeypatch.delenv("DEMO_KEY", raising=False)
    for matches, status in [([], "not_installed"), ([1, 2], "ambiguous"), ([1], "missing_key")]:
        monkeypatch.setattr(sfx_registry.metadata, "entry_points", lambda matches=matches, **kw: matches)
        registry = jobs.sfx_registry()
        assert [item["name"] for item in registry.describe()["providers"]] == ["local", "openverse", "studio"]
        assert registry.describe()["providers"][-1]["status"] == status
        with pytest.raises(ValueError, match=status):
            registry.needs_confirmation("studio")
        with pytest.raises(ValueError, match="disabled"):
            registry.search("hidden", "wind", 1, 1)


def test_plugin_discovery_and_consent(jobs, tmp_path, config, monkeypatch):
    import sys

    pytest.importorskip("mcp")
    import anyio
    from mcp.server.fastmcp import Context
    from mcp.server.fastmcp.exceptions import ToolError

    from clipflow.interfaces.mcp.tools import create_server

    metadata = tmp_path / "demo_sound-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: demo-sound\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text("[clipflow.sfx]\ndemo = demo_sound:Library\n")
    (tmp_path / "demo_sound.py").write_text(
        "class Library:\n"
        "    def __init__(self, api_key): self.key = api_key\n"
        "    def search(self, query, page, limit):\n"
        "        if query == 'error': raise RuntimeError(self.key)\n"
        "        if query == 'leak': return [{'title': self.key}], False\n"
        "        return [{'title': query, 'duration_ms': 320}], page == 1\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("DEMO_KEY", "example-private-value")
    config('[sfx.studio]\nplugin="demo"\nenabled=true\napi_key_env="DEMO_KEY"')
    args = {"provider": "studio", "query": "whoosh", "limit": 1}

    async def call(name, params):
        response = await server.call_tool(name, params)
        parts = response[0] if isinstance(response, tuple) else response
        return json.loads(parts[0].text)

    async def check():
        sources = await call("list_sfx_providers", {})
        assert sources["providers"][-1] == {"name": "studio", "status": "ready", "require_confirmation": True}
        assert "DEMO_KEY" not in str(sources)
        with pytest.raises(ValueError, match="requires confirmation"):
            jobs.sfx_registry().search("studio", "wind", 1, 1)
        with pytest.raises(ToolError, match="confirmation unavailable"):
            await call("search_provider_sfx", args)

        async def ask(self, message, schema):
            assert "studio" in message and "whoosh" in message
            return SimpleNamespace(action=action, data=schema(approve=True))

        monkeypatch.setattr(Context, "elicit", ask)
        action = "decline"
        assert await call("search_provider_sfx", args) == {"cancelled": True}
        assert "demo_sound" not in sys.modules
        action = "accept"
        result = await call("search_provider_sfx", args)
        assert result == {"results": [{"provider": "studio", "title": "whoosh", "duration_ms": 320}],
                          "next_page": 2}
        for query in ["error", "leak"]:
            with pytest.raises(RuntimeError, match="plugin failed") as exc:
                jobs.sfx_registry().search("studio", query, 1, 1, confirmed=True)
            assert "example-private-value" not in str(exc.value)

    server = create_server(jobs)
    try:
        anyio.run(check)
    finally:
        sys.modules.pop("demo_sound", None)
