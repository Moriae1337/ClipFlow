"""Check desktop launch paths and native library isolation without opening a window."""

import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.agent import live_command
from clipflow.core import processes
from tests.helpers.paths import PROJECT_ROOT


def _launch(platform, args):
    script = PROJECT_ROOT / "packaging/launch_live.py"
    launch = runpy.run_path(str(script))["launch"]
    launch.__globals__["sys"] = SimpleNamespace(frozen=True, platform=platform, argv=["player", *args])
    launch.__globals__["main"] = lambda argv: (Path.cwd(), argv)
    return launch()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_desktop_file_open_uses_private_workspace(tmp_path, monkeypatch, platform):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "my data"))
    video = "sample video.mp4"
    folder, args = _launch(platform, [video])
    expected = (
        "Library/Application Support/ClipFlow/Workspace"
        if platform == "darwin"
        else "my data/clipflow/workspace"
    )
    assert folder == tmp_path / expected
    assert args == ["live", str(tmp_path / video)]


def test_linux_desktop_ignores_relative_data_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", "relative")
    assert _launch("linux", []) == (tmp_path / ".local/share/clipflow/workspace", ["live"])


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_agent_and_explicit_folders_keep_the_callers_workspace(tmp_path, monkeypatch, platform):
    monkeypatch.chdir(tmp_path)
    args = ["live", "--folder", "output/live"]
    assert _launch(platform, args) == (tmp_path, args)
    assert _launch(platform, args[1:]) == (tmp_path, args)
    if platform == "win32":
        assert _launch(platform, []) == (tmp_path, ["live"])


def test_player_probe_detects_missing_video_modules_without_loading_them(monkeypatch):
    import importlib.util

    find = importlib.util.find_spec
    load = importlib.import_module

    def check(name, *args, **kwargs):
        assert name not in {"cv2", "av", "numpy"}
        return load(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "av" else find(name))
    monkeypatch.setattr(importlib, "import_module", check)
    rows = {row["name"]: row for row in live_command.requirements(probe_only=True)}
    assert not rows["PyAV"]["ok"] and rows["PyAV"]["required"]
    assert rows["OpenCV"]["ok"] and rows["NumPy"]["ok"]


def test_linux_player_uses_qt_plugins_after_importing_opencv(monkeypatch):
    key = "QT_QPA_PLATFORM_PLUGIN_PATH"
    monkeypatch.setenv(key, "/app/PySide6/Qt/plugins")
    monkeypatch.setattr(live_command, "sys", SimpleNamespace(platform="linux", stderr=None))

    def requirements(*, probe_only):
        assert not probe_only
        os.environ[key] = "/app/cv2/qt/plugins"
        return [{"required": True, "ok": False}]

    monkeypatch.setattr(live_command, "requirements", requirements)
    monkeypatch.setattr(live_command, "describe", lambda rows: "unavailable")
    assert live_command._open_player(Path.cwd()) == 1
    assert os.environ[key] == "/app/PySide6/Qt/plugins"


@pytest.mark.parametrize("tool", ["ffmpeg", "ffprobe"])
def test_linux_system_media_tools_use_original_library_path(monkeypatch, tool):
    monkeypatch.setattr(processes, "sys", SimpleNamespace(platform="linux", frozen=True))
    source = {"LD_LIBRARY_PATH": "/app/_internal", "LANG": "C"}
    options = processes._isolated([tool], {"env": source})
    assert options["env"] == {"LANG": "C"}
    source["LD_LIBRARY_PATH_ORIG"] = "/system"
    options = processes._isolated([tool], {"env": source})
    assert options["env"]["LD_LIBRARY_PATH"] == "/system"
    assert source["LD_LIBRARY_PATH"] == "/app/_internal"
    assert processes._isolated(["clipflow"], {"env": source})["env"] == source
