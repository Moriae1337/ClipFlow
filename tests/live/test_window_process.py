import os
import subprocess
import sys
import time

import pytest

from clipflow.agent import live_launch
from clipflow.live import presence
from tests.helpers.paths import PROJECT_ROOT

pytest.importorskip("PySide6.QtMultimedia")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

from clipflow.live.window import instance
from clipflow.live.window.main import LiveWindow


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("PYTHONPATH", str(PROJECT_ROOT))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.delenv("CLIPFLOW_LIVE_BACKGROUND", raising=False)
    return tmp_path


def test_player_excludes_other_processes_and_agent_launches_until_exit(profile, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_OPEN_LIVE", "1")
    monkeypatch.setattr(live_launch, "_offered", set())
    monkeypatch.setattr(live_launch.processes, "popen", lambda *a, **kw: pytest.fail("Unexpected player"))
    check = """from clipflow.live import presence
import os
with presence.player() as owner:
    os._exit(0 if owner else 1)
"""

    def claim():
        return subprocess.run([sys.executable, "-c", check], cwd=profile, timeout=15).returncode

    with presence.player() as owner:
        assert owner and presence.player_open()
        assert not live_launch.open_for_edit(profile / "other", profile)
        assert claim() == 1
    assert claim() == 0
    assert not presence.player_open()
    with presence.player() as owner:
        assert owner


def _launch(app, cwd, *args, background=False):
    # If a regression opens a second player, exit its event loop with an unmistakable status.
    script = """import sys
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from clipflow.cli import main
app = QApplication([])
QTimer.singleShot(0, lambda: app.exit(77))
sys.exit(main(["live", *sys.argv[1:]]))
"""
    env = dict(os.environ, CLIPFLOW_LIVE_BACKGROUND="1" if background else "0")
    with subprocess.Popen([sys.executable, "-c", script, *args], cwd=cwd, env=env) as child:
        deadline = time.monotonic() + 20
        try:
            while child.poll() is None and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            assert child.poll() == 0
        finally:
            if child.poll() is None:
                child.kill()


def test_relaunch_restores_the_player_and_only_explicit_requests_switch_edits(profile):
    app = QApplication.instance() or QApplication([])
    first, other = profile / "first", profile / "other project"
    first.mkdir()
    other.mkdir()
    with presence.player() as owner:
        assert owner
        window = LiveWindow(first, profile / "tmp", base=profile)
        try:
            with instance.listen(window.activate):
                window.showMinimized()
                _launch(app, profile, "--folder", str(other), background=True)
                assert window.isMinimized() and window.session.folder == first
                _launch(app, profile)
                assert not window.isMinimized() and window.session.folder == first
                assert not (profile / "output/live").exists()
                _launch(app, profile, "--project", str(other))
                assert window.session.folder == other / "output/live"
                assert presence.watched(window.session.folder) and not presence.watched(first)
                _launch(app, profile, "--folder", "output/live")
                assert window.session.folder == profile / "output/live"
        finally:
            window.close()
            app.processEvents()


@pytest.mark.parametrize(
    "platform,launcher", [("darwin", "ClipFlowLive"), ("linux", "ClipFlow"), ("win32", "ClipFlowLive.exe")]
)
def test_packaged_agent_starts_the_desktop_launcher(tmp_path, monkeypatch, platform, launcher):
    folder = tmp_path / "output/live"
    (tmp_path / launcher).touch()
    started = []
    runtime = SimpleNamespace(frozen=True, platform=platform, executable=str(tmp_path / "agent"))
    monkeypatch.setattr(live_launch, "sys", runtime)
    monkeypatch.setattr(live_launch, "_opened", {})
    monkeypatch.setattr(live_launch, "_offered", set())
    monkeypatch.setattr(live_launch, "find_spec", lambda name: object())
    monkeypatch.setattr(live_launch, "_screen", lambda env: {"DISPLAY": ":0"})
    monkeypatch.setattr(live_launch.processes, "popen", lambda command, **options: started.append(command))
    monkeypatch.setenv("CLIPFLOW_OPEN_LIVE", "1")
    assert live_launch.open_for_edit(folder, tmp_path)
    assert started == [[str(tmp_path.resolve() / launcher), "live", "--folder", str(folder)]]
