"""Check discovery and playback across independent project and library scopes."""

import subprocess
import time
from pathlib import Path

import pytest

from clipflow.application.live_library import Library, preview
from clipflow.sdk import CustomVFXLibrary


def make_package(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    author = tmp_path / "author"
    author.mkdir()
    (author / "fx.py").write_text("raise RuntimeError('never import')\ndef render(frame, ctx, params): return frame\n")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=160x90:d=1",
                    "-an", "-c:v", "libx264", str(author / "demo.mp4")], check=True)
    api = CustomVFXLibrary(author)
    return api, api.save("hotspots", source="fx.py", preview="demo.mp4", name="Hotspots",
                         description="Isolate bright colored highlights.", tags=["S_Hotspots", "neon"])


def test_shared_registry_previews_and_integrity(tmp_path, monkeypatch):
    from clipflow.application.mcp.vfx import cards
    from clipflow.application.mcp.workspace import Workspace

    api, local = make_package(tmp_path, monkeypatch)
    library = Library(tmp_path)
    assert not library.page("effects", "hotspots")["items"]
    receipt = api.publish(local["slug"], revision=local["revision"])
    row, = library.page("effects", "S_Hotspots colored")["items"]
    assert row["key"] == "python:" + receipt["revision"]
    assert row["scope"] == "personal"
    assert row["key"] in {card.key for card in cards(Workspace(tmp_path))}
    assert Library(api.root).page("effects", "hotspots")["total"] == 1
    view = preview(library, "effects", row["key"], tmp_path / "previews")
    assert Path(view["image"]).is_file() and view["play"] == "video" and not view["motion"]
    assert Path(view["media"]) == Path(receipt["path"]) / "preview.mp4"
    (Path(receipt["path"]) / "effect.py").write_text("pass")
    broken = preview(library, "effects", row["key"], tmp_path / "previews")
    assert "changed" in broken["problem"] and not broken["play"]


def test_open_qt_panel_detects_publication(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtMultimedia")
    from PySide6.QtWidgets import QApplication, QWidget

    from clipflow.interfaces.commands.live_qt_panels import Background, LibraryPanel
    from clipflow.interfaces.commands.live_review import ReviewSession

    app = QApplication.instance() or QApplication([])
    def wait(predicate):
        end = time.monotonic() + 15
        while time.monotonic() < end:
            app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        raise AssertionError(panel.footer.text())

    api, local = make_package(tmp_path, monkeypatch)
    window = QWidget()
    window.resize(1200, 760)
    background = Background()
    session = ReviewSession(tmp_path / "live", tmp_path / "cache", base=tmp_path)
    panel = LibraryPanel(window, session, background)
    window.show()
    try:
        panel.filter.setText("s_hotspots")
        panel.open()
        wait(lambda: panel.visual_stamp and panel.list.count() == 0)
        panel.typing.stop()
        api.publish("hotspots", revision=local["revision"])
        wait(lambda: panel.preview.mode == "video" and panel.list.count() == 1)
        assert panel.tabs.count() == 8
        assert "colored highlights" in panel.detail.text()
        assert "personal" in panel.meta.text()
        panel.preview.toggle_play()
        wait(lambda: panel.preview.playing())
    finally:
        panel.hide()
        panel.motion.close()
        background.close()
        window.close()

def test_personal_shot_recipe_appears_in_effects(tmp_path, monkeypatch):
    from clipflow.application.mcp.custom_recipes import publish_visual, save_custom
    from clipflow.application.mcp.workspace import Workspace

    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "personal"))
    author = tmp_path / "author"
    author.mkdir()
    ws = Workspace(author)
    lib = Library(tmp_path)
    assert not lib.page("effects", "prism glow")["items"]
    saved = save_custom(ws, "Prism Glow", 30, None, {"effects": [{"kind": "bloom"}]}, 12, None, False)
    publish_visual(ws, {"recipe_id": saved["id"], "description": "Bright particles", "tags": ["neon"]})
    row, = lib.page("effects", "prism neon")["items"]
    assert row["key"] == saved["id"] and row["scope"] == "personal"
    assert Path(preview(lib, "effects", row["key"], tmp_path / "preview")["image"]).is_file()
