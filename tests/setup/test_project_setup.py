import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from clipflow.agent import project_setup
from clipflow.cli import main
from clipflow.setup import settings


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_MODELS_DIR", "CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(settings, "settings_file", lambda: tmp_path / "settings.json")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setattr("shutil.which", lambda name: None)
    python = tmp_path / "ClipFlow Ї" / "python.exe"
    python.parent.mkdir()
    python.with_name("clipflow-mcp.exe").touch()
    monkeypatch.setattr(sys, "executable", str(python))
    (tmp_path / "video Ї").mkdir()
    yield tmp_path
    (tmp_path / "settings.json").unlink(missing_ok=True)
    settings.refresh()  # Drop the values this test saved from the environment.


@pytest.mark.parametrize(("agent", "name"), [
    ("claude", ".mcp.json"), ("gemini", ".gemini/settings.json"), ("antigravity", ".agents/mcp_config.json"),
])
def test_project_connection_keeps_other_servers(home: Path, agent: str, name: str) -> None:
    root = home / "video Ї"
    path = root / name
    path.parent.mkdir(exist_ok=True)
    path.write_text('{"mcpServers": {"other": {}}}')
    project_setup.connect(root, agent)
    project_setup.connect(root, agent)
    assert json.loads(path.read_bytes())["mcpServers"] == {
        "other": {},
        "clipflow": {"command": str(home / "ClipFlow Ї/clipflow-mcp.exe"), "args": ["--workspace", str(root)]},
    }


def test_codex_entry_moves_and_keeps_its_other_settings(home: Path) -> None:
    root, path = home / "video Ї", home / "codex/config.toml"
    project_setup.connect(root, "codex")
    path.write_text('# mine\n[mcp_servers.clipflow]\ntool_timeout_sec = 2400\ncommand = "old"\nargs = [\n  "--workspace", "x",\n]\n'
                    'cwd = "x"\n\n[mcp_servers.clipflow.env]\nA = "1"\n\n[mcp_servers.other]\ncommand = "b"\n', encoding="utf8")
    project_setup.connect(root, "codex")
    text = path.read_text("utf8")
    assert text.startswith("# mine\n")
    assert tomllib.loads(text)["mcp_servers"] == {
        "clipflow": {"tool_timeout_sec": 2400, "command": str(home / "ClipFlow Ї/clipflow-mcp.exe"),
                     "args": ["--workspace", str(root)], "cwd": str(root), "env": {"A": "1"}},
        "other": {"command": "b"},
    }


def test_codex_entry_that_cannot_move_is_reported(home: Path) -> None:
    path = home / "codex/config.toml"
    path.parent.mkdir()
    for text in ('[mcp_servers]\nclipflow = {command = "a"}\n', '[mcp_servers.dev]\ncommand = "clipflow-mcp"\n'):
        path.write_text(text)
        with pytest.raises(ValueError, match="config.toml"):
            project_setup.connect(home / "video Ї", "codex")
        assert path.read_text() == text


@pytest.mark.parametrize(("code", "text", "fails"), [(0, "", False), (1, "clipflow already exists", False), (1, "denied", True)])
def test_client_program_adds_the_server(home: Path, monkeypatch, code: int, text: str, fails: bool) -> None:
    calls = []

    def run(command, **options):
        calls.append((command, options["cwd"]))
        return subprocess.CompletedProcess(command, code, "", text)

    monkeypatch.setattr("shutil.which", lambda name: name)
    monkeypatch.setattr(project_setup.processes, "run", run)
    root = home / "video Ї"
    if fails:
        with pytest.raises(OSError, match="denied"):
            project_setup.connect(root, "claude")
    else:
        project_setup.connect(root, "claude")
    server = str(home / "ClipFlow Ї/clipflow-mcp.exe")
    assert calls == [(["claude", "mcp", "add", "clipflow", "--", server, "--workspace", str(root)], root)]


def test_python_note_is_replaced_and_user_text_stays(home: Path, monkeypatch) -> None:
    path = home / "video Ї/CLAUDE.md"
    path.write_text("@AGENTS.md\nMy rule\n", encoding="utf8")
    project_setup.remember_python(path.parent, "claude")
    monkeypatch.setattr(sys, "executable", "/new/python")
    project_setup.remember_python(path.parent, "claude")
    text = path.read_text("utf8")
    assert text.startswith("@AGENTS.md\nMy rule\n") and text.count("ClipFlow scripts") == 1 and "/new/python" in text


def test_shared_folder_keeps_an_earlier_choice(home: Path) -> None:
    assert project_setup.shared_folder(None) == home / "ClipFlowData"
    assert project_setup.shared_folder(home / "Other") == home / "Other"
    assert project_setup.shared_folder(None) == home / "Other"
    settings.save("CLIPFLOW_DATA_DIR", "")
    settings.save("CLIPFLOW_MODELS_DIR", str(home / "models"))
    assert project_setup.shared_folder(None) is None


def test_setup_stops_at_a_missing_folder(home: Path, capsys) -> None:
    assert main(["setup", str(home / "absent"), "--agent", "claude"]) == 1
    assert "Create it first" in capsys.readouterr().err
    assert not (home / "ClipFlowData").exists()


def test_setup_reports_folder_names_outside_the_code_page(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "clipflow.cli", "setup", str(tmp_path / "Відео"), "--agent", "claude"]
    done = subprocess.run(command, capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"}, timeout=60)
    assert done.returncode == 1
    assert "Відео is not a folder" in done.stderr.decode("utf8")
