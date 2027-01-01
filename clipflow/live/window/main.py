"""Show live revisions in a cross-platform Qt window with sound and exact frame stepping."""

import sys
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import (
    QCloseEvent,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QKeyEvent,
    QPainter,
    QPaintEvent,
    QPixmap,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from clipflow.live import presence
from clipflow.live.edits.versions import revision_key
from clipflow.live.media import loudness
from clipflow.live.session import ReviewSession
from clipflow.live.window import instance
from clipflow.live.window.keyboard import Keyboard, latin_key
from clipflow.live.window.open_project import OpenProject
from clipflow.live.window.panels.stack import UNLIT, PanelStack
from clipflow.live.window.player.compare import Comparison
from clipflow.live.window.player.controls import AgentLine, FormatPicker, SpeedButton, UpwardComboBox
from clipflow.live.window.player.fullscreen import FullScreen
from clipflow.live.window.player.player import Player
from clipflow.live.window.player.rail import Rail
from clipflow.live.window.player.screen import Screen
from clipflow.live.window.storage import LiveStorage
from clipflow.live.window.strips.changes import ChangePanel
from clipflow.live.window.strips.notes import NotePanel
from clipflow.live.window.strips.replay import ReplayPanel
from clipflow.live.window.strips.sketch import SketchPad
from clipflow.live.window.ui.icons import icon
from clipflow.live.window.ui.style import (
    AMBER,
    BLUE,
    DIM,
    SOFT,
    Appearance,
    Wallpaper,
    enable_background_alpha,
)
from clipflow.live.window.ui.widgets import Background, PlaybackButton, label, version_label
from clipflow.live.window.video_files import VideoFiles


class LiveWindow(QWidget):
    """Follow one live folder: newest revisions and the session line.

    Attributes:
        current: The version on screen (`id`, `path`, `name`); `meta` stays `None` until it has opened.
        items: Every version in the folder, oldest first.
    """

    def __init__(self, folder: Path, tmp: Path, base: Optional[Path] = None, poll_ms: int = 700) -> None:
        super().__init__()
        # Qt needs the alpha channel before the native window is created.
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._alpha_ready = False
        self.session = ReviewSession(folder, tmp, base=base)
        self.items: list[dict] = []
        self.current: Any = None  # The version on screen; None while there is none.
        self.meta: Optional[dict] = None
        self.player = Player(self)
        self.files = VideoFiles(self)
        self.keyboard = Keyboard(self)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.decoder = Background(skip_stale=True)
        # Comparing two videos can take seconds and must never queue ahead of a seek.
        self._comparisons = Background(skip_stale=True)
        self.background = Background()
        self.hearing = Background(skip_stale=True)
        self.storage = LiveStorage(self)
        self.readers = (self.decoder, self._comparisons, self.hearing, self.storage.read, self.storage.write)

        self.setObjectName("root")
        self.setWindowIcon(app_icon())
        self.setWindowTitle("ClipFlow")
        self.wallpaper = Wallpaper(Appearance.load())
        self.wallpaper.look.apply(self)
        self.resize(1100, 720)
        self._build()
        self.player.connect_view()
        self.project = OpenProject(self, poll_ms)
        self.keyboard.bind()
        self.project.refresh()
        self.updates = None
        if getattr(sys, "frozen", False) and sys.platform in {"win32", "darwin", "linux"}:
            from clipflow.live.window.updates import Updates

            self.updates = Updates(self)

    def set_appearance(self, look: Appearance, source: QPixmap) -> None:
        """Keep playback, panels and unsaved notes in place while changing appearance."""
        previous = self.wallpaper.look
        self.wallpaper.update(look, source)
        if (previous.color, previous.font, previous.size) != (look.color, look.font, look.size):
            look.apply(self)
            # Qt may still report the old window palette while applying the new style.
            color = look.foreground
            self.play.set_colors(color, color)
            self.loop.set_colors(SOFT, color)
            self.comparison.label()
        self.preview_opacity(look.opacity, look.background_opacity)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._prepare_background()

    def _prepare_background(self) -> None:
        if self.wallpaper.background_opacity < 100 and not self._alpha_ready:
            try:
                self._alpha_ready = enable_background_alpha(self)
            except OSError:
                self._alpha_ready = False
            if not self._alpha_ready:
                self.wallpaper.background_opacity = 100
                self.show_message("Background transparency is unavailable on this display.")

    def preview_opacity(self, wallpaper: int, background: int) -> None:
        """Repaint both layers without changing the saved settings during a drag."""
        self.wallpaper.opacity = wallpaper
        self.wallpaper.background_opacity = background
        self._prepare_background()
        self.update()
        self.view.update()
        for panel in self.panels.made.values():
            panel.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        with QPainter(self) as painter:
            self.wallpaper.draw(self, painter)

    # Layout

    def _build(self) -> None:
        """Stack the window: top bar, picture, note and history strips, seek rail and controls."""
        top = self._build_top()
        self._build_stage()
        self._build_strips()
        bottom = self._build_controls()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        self.header = QWidget()
        self.header.setLayout(top)
        root.addWidget(self.header)
        root.addWidget(self.stage, 1)
        self.review = QWidget()
        review = QVBoxLayout(self.review)
        review.setContentsMargins(0, 0, 0, 0)
        review.setSpacing(4)
        review.addWidget(self.note_panel)
        review.addWidget(self.change_panel)
        review.addWidget(self.replay)
        review.addWidget(self.task)
        root.addWidget(self.review)
        self.transport = QWidget()  # Hidden while a panel covers the picture these controls are for.
        self.transport.setObjectName("transport")
        self.transport.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)  # Opaque over a full-screen picture.
        self.transport.setStyleSheet("Cover > #transport { background: palette(window); }")
        controls = QVBoxLayout(self.transport)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(4)
        seek_row = QHBoxLayout()
        seek_row.setContentsMargins(12, 0, 12, 0)
        seek_row.addWidget(self.seek)
        controls.addLayout(seek_row)
        controls.addLayout(bottom)
        root.addWidget(self.transport)
        self.full = FullScreen(self)
        self.full_button.clicked.connect(self.full.toggle)

    def _build_top(self) -> QHBoxLayout:
        """Make the status line and the buttons that open panels."""
        top = QHBoxLayout()
        top.setContentsMargins(12, 4, 12, 4)
        self.status = label("", DIM)
        top.addWidget(self.status, 1)
        self.latest = QCheckBox("latest")
        self.latest.setChecked(True)
        self.latest.setToolTip("Follow new renders")
        self.latest.toggled.connect(lambda on: self.select_latest() if on else None)
        self.notes = QPushButton("notes 0")
        self.notes.setToolTip("Review comments (N)")
        self.buttons = {}
        for name, tip in (("projects", "Projects: all your edits (Ctrl+P)"),
                          ("settings", "Settings: appearance, folders, models and tools (Ctrl+,)"),
                          ("library", "Library: this edit's shots, effects and sounds (Ctrl+L)"),
                          ("help", "Keys and help (F1)"),
                          ("save", "Export the version on screen as an MP4 file (Ctrl+S)")):
            widget = QPushButton()
            widget.setIcon(icon(name))
            widget.setIconSize(QSize(17, 17))
            widget.setToolTip(tip)
            widget.setStyleSheet(UNLIT)
            widget.setCursor(Qt.CursorShape.PointingHandCursor)
            self.buttons[name] = widget
        top.addWidget(self.latest)
        top.addSpacing(10)
        top.addWidget(self.notes)
        for widget in self.buttons.values():
            top.addWidget(widget)
        return top

    def _build_stage(self) -> None:
        """Make the picture and the panels that cover it."""
        self.view = Screen()
        self.view.clicked.connect(self._open_if_empty)
        self.view.wallpaper = self.wallpaper
        self.view.zoomed.connect(lambda zoom: self.show_message(
            f"Zoom {zoom:.0%}. Drag to look around, 0 fits." if zoom > 1 else "Fit to window."))
        # The stage holds one picture, or several in compare mode; panels cover all of it.
        self.stage = QWidget()
        self.stage.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.grid = QGridLayout(self.stage)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(4)
        self.grid.addWidget(self.view, 0, 0)
        self.comparison = Comparison(self)
        self.panels = PanelStack(self)
        self.buttons["save"].clicked.connect(self.files.save)

    def _open_if_empty(self) -> None:
        if self.current is None:
            self.files.choose()

    def _build_strips(self) -> None:
        """Make the strips under the picture: agent line, notes, changes, replay and the seek rail."""
        self.task = AgentLine()
        self.task.go.connect(lambda: self.project.follow_agent())
        self.task.stay.connect(lambda: self.project.continue_here())
        self.note_panel = NotePanel(self)
        self.notes.clicked.connect(self.note_panel.toggle_notes)
        self.note_panel.finished.toggled.connect(self.draw_rail)
        self.sketch = SketchPad(self)
        self.replay = ReplayPanel(self)
        self.change_panel = ChangePanel(self)
        self.change_panel.wanted.connect(self.show_in_library)
        self.change_panel.opened.connect(self.replay.go)
        self.seek = Rail()
        self.seek.setEnabled(False)
        self.seek.sliderMoved.connect(self.player.scrub)
        self.seek.setContentsMargins(12, 0, 12, 0)

    def _build_controls(self) -> QHBoxLayout:
        """Make the playback row."""
        bottom = QHBoxLayout()
        bottom.setContentsMargins(12, 0, 12, 8)
        color = self.wallpaper.look.foreground
        self.play = PlaybackButton("play", "pause", ("Play", "Pause"), "Space", (color, color))
        self.play.clicked.connect(self.player.toggle_play)
        self.restart = QPushButton("|<")
        self.restart.setToolTip("Play from the beginning (Home)")
        self.restart.clicked.connect(self.player.restart_play)
        self.clock = label("00:00.00", DIM)
        self._build_versions()
        self._build_tools()
        self._build_sound()
        widget: QWidget
        for widget in (self.play, self.restart, self.clock):
            bottom.addWidget(widget)
        self.clock.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        bottom.addWidget(self.edit_controls, 1)
        for widget in (self.mute, self.volume, self.speed, self.loop, self.mark, self.full_button):
            bottom.addWidget(widget)
        return bottom

    def _build_versions(self) -> None:
        """Make the frame counter, the format and the choice of version."""
        self.counter = label("F0/0", DIM)
        self.format = QPushButton()
        self.format.setToolTip("Size and frame rate of this version. Click to change them for the next one.")
        self.format.setCursor(Qt.CursorShape.PointingHandCursor)
        self.formats = FormatPicker(self, self.format)
        self.format.clicked.connect(self.formats.offer)
        self.format.hide()
        self.versions = UpwardComboBox()
        self.versions.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.versions.setMinimumWidth(120)  # A long name must not widen the window.
        self.versions.activated.connect(self.pick_version)
        self.versions.highlighted.connect(self.storage.highlight)
        self.compare = QPushButton("compare")
        self.compare.setToolTip("Several versions side by side (C)")
        self.compare.clicked.connect(self.comparison.toggle)
        self.changes_button = QPushButton("changes")
        self.changes_button.setToolTip("Project files, agent actions and version changes (D)")
        self.changes_button.clicked.connect(self.change_panel.toggle)
        self.edit_controls = QWidget()
        editing = QHBoxLayout(self.edit_controls)
        editing.setContentsMargins(0, 0, 0, 0)
        editing.addWidget(self.counter)
        editing.addWidget(self.format)
        editing.addWidget(self.versions, 1)
        editing.addWidget(self.compare)
        editing.addWidget(self.changes_button)

    def _build_tools(self) -> None:
        """Make the loop, note and full screen buttons."""
        self.loop = PlaybackButton("loop", "loop", ("Loop the [ ] range", "Stop looping"), "L",
                                   (SOFT, self.wallpaper.look.foreground))
        self.loop.clicked.connect(self.player.toggle_loop)
        self.mark = QPushButton("note")
        self.mark.setStyleSheet(f"color: {BLUE};")
        self.mark.setToolTip("Comment on this frame or range (M)")
        self.mark.clicked.connect(self.note_panel.write_note)
        self.full_button = QPushButton()
        self.full_button.setIcon(icon("fullscreen"))
        self.full_button.setIconSize(QSize(15, 15))
        self.full_button.setToolTip("Full screen (F)")

    def _build_sound(self) -> None:
        """Make the mute button, the speed and the volume."""
        self.mute = PlaybackButton("sound", "muted", ("Mute", "Unmute"), colors=(SOFT, AMBER))
        self.player.audio.mutedChanged.connect(self.mute.set_active)
        self.mute.clicked.connect(self.player.toggle_mute)
        self.speed = SpeedButton()
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(50)
        self.player.audio.setVolume(self.volume.value() / 100)
        self.volume.setFixedWidth(80)
        self.volume.valueChanged.connect(lambda v: self.player.audio.setVolume(v / 100))

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.panels.fit()

    # Background work

    def run_job(self, channel: str, work: Callable[[], object], then: Callable[[Any], object]) -> None:
        """Queue work; within a channel only the newest request runs and answers."""
        def failed(message):
            if channel == "frame":
                self.player.stepping = None
            self.show_message(message[:200])

        jobs = self._comparisons if channel == "changes" else self.decoder
        jobs.call(channel, work, then, failed)

    # Versions

    def show_versions(self, files: dict[str, Path]) -> None:
        """List the published versions, keeping the one on screen unless the newest is followed."""
        ids = list(files)
        if ids != [item["id"] for item in self.items]:
            self.storage.touch(changed=True)
            self.items = [dict(id=key, path=path, name=path.stem.rsplit("-tmp", 1)[0]) for key, path in files.items()]
            self.versions.clear()
            for index, item in enumerate(self.items):
                self.versions.addItem(f"{version_label(index)}  -  {item['name']}")
            if not self.items:
                self._clear()
            elif self.latest.isChecked() or self.current is None or self.current["id"] not in files:
                self.select_latest()
            else:
                self.versions.setCurrentIndex(ids.index(self.current["id"]))
        self.sync_activity()

    def sync_activity(self) -> None:
        """Read the agent line, its actions and the notes again."""
        self.task.follow(self.session)
        self.change_panel.load_history()
        self.note_panel.sync()

    def draw_rail(self) -> None:
        """Pass the notes, the range and the changes of the shown version to the seek rail."""
        times = self.player.frame_times()
        rail = self.seek
        rail.duration = (self.meta or {}).get("duration") or 0.0
        rail.notes = [(times[f], note["status"]) for note in self.note_panel.notes
                      if (f := self.note_panel.note_frame(note)) is not None and 0 <= f < len(times)]
        first, last = (times[f] if f is not None and f < len(times) else None for f in self.player.range)
        rail.range = first, last
        shown = not self.change_panel.isHidden() and self.change_panel.changes
        rail.changes = [(c["start"], c["end"]) for c in self.change_panel.changes or ()] if shown else []
        rail.update()

    def _cancel_version_replies(self) -> None:
        """Discard late results from the old video without interrupting pending writes."""
        self.change_panel.cancel_comparison()
        self._comparisons.cancel("changes")
        self.hearing.cancel("loudness")
        for channel in ("load", "answered", "frame", "ahead"):
            self.decoder.cancel(channel)
        for channel in ("notes", "add", "decision"):
            self.background.cancel(channel)

    def _clear(self) -> None:
        self.storage.reset()
        self._cancel_version_replies()
        self.current = self.meta = None
        if self.note_panel.writing:
            self.note_panel.close_notes()
        self.player.close()
        self.view.frame = None
        self.view.hint = "Click or drop a video here   (Ctrl+O)"
        self.view.show_still(None)
        self.seek.setEnabled(False)
        self.seek.show_levels(())
        self.counter.setText("F0/0")
        self.player.clear_range()
        self.note_panel.show_rows([])
        self.status.setText("Waiting for renders")
        self.format.hide()

    def unload(self) -> None:
        """Leave the picture empty and release every version."""
        if self.comparison.followers:
            self.comparison.end()
        self.items, self.player.at = [], 0.0
        self.versions.clear()
        self._clear()

    def select_latest(self) -> None:
        """Open the newest version."""
        if self.items:
            self.select(len(self.items) - 1)

    def select(self, index: int, at: Optional[float] = None) -> None:
        """Show version `index` at `at` seconds, or at the current moment."""
        item = self.items[index]

        def resume() -> None:
            current_index = self.version_index(item["id"])
            if current_index is not None:
                self.select(current_index, at)

        self.versions.setCurrentIndex(index)
        if not item["path"].is_file():
            self.change_panel.defer_comparison()
        if self.storage.prepare("select", item, resume, at=at):
            return
        if self.current and self.current["id"] == item["id"]:
            if at is not None:
                self.player.go_to_time(at)
            return
        self.storage.touch(changed=True)
        self._cancel_version_replies()
        self.player.leave_version(at)
        if self.note_panel.writing:
            self.note_panel.close_notes()
        self.player.clear_range(keep_carry=True)
        playing = self.player.playing()
        self.current, self.meta, self.player.stepping = item, None, None
        self.note_panel.stamp = None
        self.view.show_still(None)
        self.view.hint = "loading..."
        self.player.open(item["path"], playing)
        revision = item["id"]
        self.run_job("load", lambda: self.session.execute(dict(action="load", revision=revision)), self._loaded)

    def _loaded(self, result: dict) -> None:
        self.meta = result
        if self.comparison.followers:
            self.comparison.label()
        self.formats.show(result["wanted"])
        self.seek.setEnabled(True)
        notes = result.get("notes") or []
        self.player.restore_range()
        self.note_panel.show_rows(notes)
        self.change_panel.load()
        path = self.current["path"]
        self.hearing.call("loudness", lambda: loudness(path), self.seek.show_levels, self.show_message)
        self.note_panel.stamp = self.note_panel.store_stamp()
        self.player.show_opened()
        self.full.say(self.versions.currentText())

    def version_keys(self) -> dict[str, int]:
        """Return the keys of the listed versions, oldest first."""
        return {revision_key(item["path"]): index for index, item in enumerate(self.items)}

    def pick_version(self, index: int) -> None:
        """Follow new renders only when the user picks the newest version."""
        if 0 <= index < len(self.items):
            self.latest.setChecked(index == len(self.items) - 1)
            self.select(index)

    def step_version(self, delta: int) -> None:
        """Open the next or previous version."""
        if not self.items or self.current is None:
            return
        index = max(0, min(len(self.items) - 1, self.versions.currentIndex() + delta))
        self.pick_version(index)

    def show_in_library(self, category: str, title: str, key: str) -> None:
        """Open the Library at one item."""
        self.panels.toggle("library")
        self.panels["library"].show_item(category, title, key)

    def version_index(self, revision: Optional[str]) -> Optional[int]:
        """Return the place of a version in the list, or None."""
        return next((i for i, item in enumerate(self.items) if item["id"] == revision), None)

    def cycle_version(self, direction: int) -> None:
        """Go to the next (1) or previous (-1) version at the same moment, wrapping around the list."""
        if len(self.items) < 2 or not self.meta:
            return
        index = self.versions.currentIndex()
        target = (index + direction) % len(self.items)
        first, last = self.player.range
        if first is not None and last is not None:
            times = self.player.frame_times()
            self.player.carry = (times[first], times[last], self.player.looping)
        self.pick_version(target)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = [url for url in event.mimeData().urls() if url.isLocalFile()]
        if urls:
            self.files.open(urls[0].toLocalFile())

    def event(self, event: Any) -> bool:
        # Tab normally moves keyboard focus; here it walks through the versions.
        if (event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab)
                and not self.note_panel.writing and not self.panels.shown()):
            if not event.isAutoRepeat():
                self.cycle_version(-1 if event.key() == Qt.Key.Key_Backtab else 1)
            return True
        return super().event(event)

    # Panels and window

    def close_strips(self, keep: Optional[QWidget] = None) -> bool:
        """Close other review strips unless that would discard a draft."""
        if keep is not self.note_panel and self.note_panel.writing:
            self.show_message("Save or cancel the note first.")
            return False
        if keep is not self.note_panel and not self.note_panel.isHidden():
            self.note_panel.close_notes()
        if keep is not self.change_panel and not self.change_panel.isHidden():
            self.change_panel.toggle()
        if keep is not self.replay and not self.replay.isHidden():
            self.replay.toggle()
        return True

    def show_transport(self, shown: bool) -> None:
        """Show the playback controls, or give their room to the open panel, within one repaint."""
        if self.full.active:
            return  # There they come and go with the pointer.
        if self.transport.isHidden() == shown:
            self.review.setVisible(shown)
            self.transport.setVisible(shown)
            layout: Any = self.layout()
            layout.activate()
            self.panels.fit()
            if shown and self.note_panel.writing:
                self.note_panel.comment.setFocus()

    def activate(self, folder: Optional[Path]) -> bool:
        """Restore the player without disturbing the current edit on a plain relaunch."""
        target = QApplication.activeModalWidget() or self.full.cover or self
        target.setWindowState(target.windowState() & ~Qt.WindowState.WindowMinimized)
        target.raise_()
        target.activateWindow()
        if folder is None:
            return True
        if self.note_panel.writing or QApplication.activeModalWidget() is not None:
            self.show_message("Finish the current dialog or note before opening another edit.")
            return False
        if shown := self.panels.shown():
            self.panels.toggle(shown)
        if folder != self.session.folder or self.session.viewed is not None:
            self.project.show(self.session.show(folder, None))
        else:
            self.project.refresh()
        return True

    def request(self, request: dict, done: Callable, failed: Optional[Callable] = None, *,
                channel: Optional[str] = None) -> None:
        """Run a session command in the background, keeping only the latest reply per channel."""
        self.background.call(channel or request["action"], lambda: self.session.execute(request),
                             done, failed or self.show_message)

    def toggle_on_top(self) -> None:
        """Keep the window above other programs, or stop doing so."""
        pin = Qt.WindowType.WindowStaysOnTopHint
        on = not bool(self.windowFlags() & pin)
        # `setWindowFlag` would replace the native window, which then loses the keyboard and can end up behind others.
        handle = self.windowHandle()
        handle.setFlag(pin, on)
        self.overrideWindowFlags(handle.flags())
        self.setWindowTitle("ClipFlow - on top" if on else "ClipFlow")
        covers = " Make it smaller to see the others." if self.isMaximized() else ""
        self.show_message(f"Always above other windows.{covers} Ctrl+T releases." if on else "No longer on top.")

    def show_message(self, text: str) -> None:
        """Show a short message in the status line, also over a full-screen picture."""
        self.status.setText(text)
        self.full.say(text)

        def clear():
            if self.status.text() == text:  # A newer message stays its own five seconds.
                self.status.setText("")

        QTimer.singleShot(5000, clear)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        mods, repeat = event.modifiers(), event.isAutoRepeat()
        latin = latin_key(event)
        if self.keyboard.handle_key(event.key(), mods, repeat) or (
                latin is not None and latin != event.key() and self.keyboard.handle_key(latin, mods, repeat)):
            event.accept()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.updates is not None:
            self.updates.shutdown()
        self.meta = None
        for follower in self.comparison.followers:
            follower.stop()
        self.full.leave()  # Gives the pointer back.
        self.storage.close()
        self.project.stop()
        self.player.stop()
        self.panels.stop("settings", "projects")
        self.change_panel.cancel_comparison()
        self._comparisons.close(2000)
        self.decoder.close(2000)
        self.background.close()
        self.hearing.close()
        self.panels.stop("library")
        self.project.viewing.close()
        super().closeEvent(event)


def quiet_ffmpeg() -> None:
    """Silence the FFmpeg copy bundled with Qt, which logs every opened file to the console."""
    import ctypes

    import PySide6

    root = Path(PySide6.__file__).parent
    for library in [*root.glob("avutil-*.dll"), *root.glob("Qt/lib/libavutil*")]:
        try:
            ctypes.CDLL(str(library)).av_log_set_level(-8)  # AV_LOG_QUIET
        except (OSError, AttributeError):
            continue


def app_icon() -> QIcon:
    """Return the ClipFlow icon: a prompt chevron with a cursor, drawn from SVG at every size."""
    return QIcon(str(Path(__file__).with_name("clipflow.svg")))


def run(folder: Optional[Path], base: Optional[Path] = None) -> int:
    """Open one player per profile, keeping the current edit on relaunch without a folder."""
    import os
    import tempfile

    background = os.environ.pop("CLIPFLOW_LIVE_BACKGROUND", "") == "1"
    quiet_ffmpeg()
    if sys.platform == "win32":
        import ctypes

        # Without its own app id Windows groups the window under python.exe and shows Python's icon.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ClipFlow.Player")
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("ClipFlow")
    QApplication.setWindowIcon(app_icon())
    with presence.player() as owner:
        if not owner and background:
            return 0
        if not owner and folder is None:
            return instance.forward(None)
        folder = (folder or Path("output/live")).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        if not owner:
            return instance.forward(folder)
        with tempfile.TemporaryDirectory(prefix="clipflow-live-") as tmp:
            window = LiveWindow(folder, Path(tmp), base=base)
            with instance.listen(window.activate):
                window.show()
                print(f"ClipFlow  |  Watching {folder}", flush=True)
                return app.exec()
