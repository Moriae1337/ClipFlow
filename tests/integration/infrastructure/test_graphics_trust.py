"""Exercise the local controls for graphics script consent across projects."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from clipflow.cli import main
from clipflow.core import graphics_trust


@pytest.fixture(autouse=True)
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "profile/settings.json"))


def test_consent_survives_restart_but_cannot_be_copied_to_another_profile(tmp_path, monkeypatch):
    graphics_trust.allow()
    status = subprocess.check_output(
        [sys.executable, "-m", "clipflow.cli", "graphics-trust", "status"], text=True, timeout=15,
    )
    assert "Graphics trust for all projects: allowed" in status
    saved = graphics_trust.record_path().read_bytes()
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "other/settings.json"))
    record = graphics_trust.record_path()
    record.parent.mkdir()
    record.write_bytes(saved)
    assert not graphics_trust.allowed()
    record.write_bytes(b"{")
    assert not graphics_trust.allowed()


def test_workspace_cannot_supply_its_own_grant(tmp_path):
    graphics_trust.allow()
    assert graphics_trust.allowed()
    assert not graphics_trust.allowed(tmp_path.resolve())


def test_redirected_grants_are_rejected(tmp_path):
    graphics_trust.allow()
    record = graphics_trust.record_path()
    target = tmp_path / "redirect.json"
    record.rename(target)
    try:
        record.symlink_to(target)
    except OSError:
        pytest.skip("Creating links on Windows may require developer mode")
    assert not graphics_trust.allowed()
    with pytest.raises(ValueError, match="without links"):
        graphics_trust.revoke()
    assert target.exists()


def test_cli_requires_explicit_interactive_consent(monkeypatch):
    args = ["graphics-trust", "allow"]
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr("builtins.input", lambda _: "ALLOW ALL")
    assert main(args) == 1
    assert not graphics_trust.allowed()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert main(args) == 1
    assert not graphics_trust.allowed()
    monkeypatch.setattr("builtins.input", lambda _: "ALLOW ALL")
    assert main(args) == 0
    assert graphics_trust.allowed()
    assert main(["graphics-trust", "revoke"]) == 0
    assert not graphics_trust.allowed()


def test_live_dialog_defaults_to_cancel_and_can_revoke(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

    from clipflow.live.window.panels.settings_cards import card_id
    from clipflow.live.window.panels.settings_panel import SettingsPanel
    from clipflow.live.window.widgets import Background
    from clipflow.setup import settings

    app = QApplication.instance() or QApplication([])
    window = QWidget()
    panel = SettingsPanel(window, SimpleNamespace(), Background())
    panel.ahead.stop()
    panel.loaded(dict(settings=settings.describe(), memory=dict(file=None, error="", rules=[], limit=10)))
    assert panel.section == "general"
    ids = [card_id(panel.list.item(i)) for i in range(panel.list.count())]
    panel.list.setCurrentRow(ids.index("system:graphics_trust"))
    assert panel.detail.name.text() == "Graphics trust" and panel.detail.state.text() == "Off"
    assert panel.detail.value.isHidden() and not panel.detail.action.isHidden()
    choices = iter([None, "Allow for all projects", "Revoke trust"])

    def choose(dialog):
        assert "all projects" in dialog.text()
        if not graphics_trust.allowed():
            assert ".blend" in dialog.informativeText() and "Blender Live" in dialog.informativeText()
        assert dialog.defaultButton() == dialog.button(QMessageBox.StandardButton.Cancel)
        choice = next(choices)
        if choice is None:
            dialog.defaultButton().click()
        else:
            next(button for button in dialog.buttons() if button.text() == choice).click()

    monkeypatch.setattr(QMessageBox, "exec", choose)
    for enabled in (False, True, False):
        panel.detail.action.click()
        assert graphics_trust.allowed() is enabled
        assert panel.selected_id() == "system:graphics_trust"
        assert panel.item()["on"] is enabled
        assert panel.detail.state.text() == ("On for all projects" if enabled else "Off")
        assert panel.detail.action.text() == ("Revoke trust…" if enabled else "Allow for all projects…")
    panel.list.setCurrentRow(ids.index("CLIPFLOW_MEMORY"))
    assert panel.detail.action.isHidden()
    panel.stop()
    window.close()
    app.processEvents()
