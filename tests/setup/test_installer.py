import json
import runpy
import tomllib
from pathlib import Path

import pytest

from clipflow.cli import main
from tests.helpers.paths import PROJECT_ROOT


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


def test_project_resources_include_new_skills_without_client_settings(tmp_path):
    project_files = runpy.run_path(str(PROJECT_ROOT / "setup.py"))["project_files"]
    expected = [
        ".agents/skills/clipflow-example/SKILL.md",
        ".agents/skills/clipflow-example/references/example.md",
        ".claude/skills/clipflow-example/SKILL.md",
    ]
    local = ["INDEX.md", ".claude/settings.json", ".agents/skills/private/SKILL.md", ".agents/skills/clipflow-example/notes.md"]
    for name in expected + local:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert project_files(tmp_path) == expected


def _filter():
    return runpy.run_path(str(PROJECT_ROOT / "packaging" / "bundle_files.py"))["runtime_files"]


def test_filter_only_targets_unused_files():
    keep = [
        "PySide6/plugins/multimedia/ffmpegmediaplugin.dll",
        "av.libs/avcodec.dll",
        "cv2/cv2.pyd",
        "sklearn/tree/_tree.pyd",
        "clipflow/translations/example.qm",
        "other/config.h",
    ]
    omit = [
        r"PySide6\translations\qtbase_de.qm",
        "sklearn/src/header.h",
        "sklearn/utils/helper.pyx",
        "cv2/opencv_videoio_ffmpeg500_64.dll",
    ]
    entries = [(name, name, "DATA") for name in keep + omit]
    assert _filter()(entries) == entries[: len(keep)]
