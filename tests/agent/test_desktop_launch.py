import os
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.agent import live_launch as live_command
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
