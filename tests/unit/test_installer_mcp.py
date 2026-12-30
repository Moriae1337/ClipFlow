"""Exercise installer registration with isolated client profiles."""

import json
import tomllib
from pathlib import Path

import pytest

from clipflow.cli import main


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    server = tmp_path / "ClipFlow Ї" / "clipflow-mcp.exe"
    server.parent.mkdir()
    server.touch()
    args = ["setup-mcp", "--server", str(server), "--workspace", str(tmp_path / "video Ї")]
    return args, tmp_path / "codex/config.toml", tmp_path / ".claude.json", tmp_path / ".gemini/settings.json"


def test_registration_upgrade_and_removal(profile: tuple) -> None:
    args, codex, claude, gemini = profile
    claude.write_text('{"projects": {}, "mcpServers": {"other": {}}}')
    assert main(args) == 0
    expected = {"command": args[2], "args": args[3:]}
    assert tomllib.loads(codex.read_text("utf8"))["mcp_servers"]["clipflow"] == expected
    for path in (claude, gemini):
        assert json.loads(path.read_bytes())["mcpServers"]["clipflow"] == expected

    gemini.unlink()
    codex.write_text(codex.read_text("utf8") + "enabled = false\n", encoding="utf8")
    assert main(args) == 0
    assert not gemini.exists()
    assert main([*args, "--remove"]) == 0
    assert not tomllib.loads(codex.read_text("utf8"))["mcp_servers"]["clipflow"]["enabled"]
    assert json.loads(claude.read_bytes()) == {"projects": {}, "mcpServers": {"other": {}}}


def test_preserve_custom_and_invalid_profiles(profile: tuple) -> None:
    args, codex, claude, gemini = profile
    codex.parent.mkdir()
    previous = '# comment\n[mcp_servers.dev]\ncommand = "clipflow-mcp.exe"\n'
    codex.write_text(previous)
    claude.write_text("{broken")
    assert main(args) == 1
    assert claude.read_text() == "{broken"
    assert codex.read_text() == previous
    assert gemini.is_file()
    claude.write_text("{}")
    assert main(args) == 0
    assert main([*args, "--remove"]) == 0
    assert "clipflow" not in json.loads(gemini.read_bytes())["mcpServers"]
