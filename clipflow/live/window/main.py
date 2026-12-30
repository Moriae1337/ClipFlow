"""Show live revisions in a cross-platform Qt window with sound and exact frame stepping."""

import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import (
    QEvent,
    QFileSystemWatcher,
    QSize,
    Qt,
    QTimer,
)
from PySide6.QtGui import QPainter, QPixmap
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
from clipflow.live.edits.identity import revision_key
from clipflow.live.edits.versions import session_files
from clipflow.live.review import file_activity
from clipflow.live.session.review_session import ReviewSession
from clipflow.live.soundtrack import loudness
from clipflow.live.window import instance
from clipflow.live.window.background import Background
from clipflow.live.window.format_picker import FormatPicker
from clipflow.live.window.fullscreen import FullScreen
from clipflow.live.window.icons import icon
from clipflow.live.window.keyboard import Keyboard, latin_key
from clipflow.live.window.panel_stack import UNLIT, PanelStack
from clipflow.live.window.panels.changes_panel import BROAD, ChangePanel
from clipflow.live.window.panels.compare import Comparison
from clipflow.live.window.panels.notes import NotePanel, Rail, version_label
from clipflow.live.window.panels.replay import ReplayPanel
from clipflow.live.window.panels.sketch_panel import SketchPad
from clipflow.live.window.playback import app_icon, quiet_ffmpeg
from clipflow.live.window.player import Player
from clipflow.live.window.screen import (
    AgentLine,
    Screen,
    SpeedButton,
    UpwardComboBox,
)
from clipflow.live.window.style import (
    AMBER,
    BLUE,
    DIM,
    SOFT,
    Appearance,
    Wallpaper,
    enable_background_alpha,
)
from clipflow.live.window.video_files import VideoFiles
from clipflow.live.window.widgets import PlaybackButton, label


class LiveWindow(QWidget):
    """Follow one live folder: newest revisions and the session line.

    Attributes:
        current: The version on screen (`id`, `path`, `name`); `meta` stays `None` until it has opened.
        items: Every version in the folder, oldest first.
    """

    def __init__(self, folder: Path, tmp: Path, base: Optional[Path] = None, poll_ms: int = 700):
        super().__init__()
        # Qt needs the alpha channel before the native window is created.
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._alpha_ready = False
        self.session = ReviewSession(folder, tmp, base=base)
        self.viewing = ExitStack()
        self._register(folder)
        self.items: list[dict] = []
        self.current: Optional[dict] = None
        self.meta: Optional[dict] = None
        self.player = Player(self)
        self.files = VideoFiles(self)
        self.keyboard = Keyboard(self)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.decoder = Background(skip_stale=True)
        # Comparing two videos can take seconds and must never queue ahead of a seek.
        self._comparisons = Background(skip_stale=True)

        self.setObjectName("root")
        self.setWindowIcon(app_icon())
        self.setWindowTitle("ClipFlow")
        self.wallpaper = Wallpaper(Appearance.load())
        self.wallpaper.look.apply(self)
        self.resize(1100, 720)
        self._build()
        self.player.connect_view()
        self._start_watching(poll_ms)
        self.keyboard.bind()
        self.refresh()
        self.updates = None
        if getattr(sys, "frozen", False) and sys.platform in {"win32", "darwin", "linux"}:
            from clipflow.live.window.updates import Updates

            self.updates = Updates(self)

    def set_appearance(self, look: Appearance, source: QPixmap):
        """Keep playback, panels and unsaved notes in place while changing appearance."""
        previous = self.wallpaper.look
        self.wallpaper.update(look, source)
        if (previous.theme, previous.color, previous.font, previous.size) != (look.theme, look.color, look.font, look.size):
            look.apply(self)
            color = self.palette().link().color().name()
            self.play.set_colors(color, color)
            self.loop.set_colors(SOFT, color)
            self.comparison.label()
        self.preview_opacity(look.opacity, look.background_opacity)

    def showEvent(self, event):
        super().showEvent(event)
        self._prepare_background()

    def _prepare_background(self):
        if self.wallpaper.background_opacity < 100 and not self._alpha_ready:
            try:
                self._alpha_ready = enable_background_alpha(self)
            except OSError:
                self._alpha_ready = False
            if not self._alpha_ready:
                self.wallpaper.background_opacity = 100
                self.show_message("Background transparency is unavailable on this display.")

    def preview_opacity(self, wallpaper: int, background: int):
        """Repaint both layers without changing the saved settings during a drag."""
        self.wallpaper.opacity = wallpaper
        self.wallpaper.background_opacity = background
        self._prepare_background()
        self.update()
        self.view.update()
        for panel in self.panels.made.values():
            panel.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        with QPainter(self) as painter:
            self.wallpaper.draw(self, painter)

    def _start_watching(self, poll_ms: int):
        """Follow new files in the live folder."""
        self.watcher = QFileSystemWatcher(self)
        self._scans = Background()  # Settings and directory scans can both wait on external resources.
        self._scanning = False
        self._rescan = False
        self._revision_epoch = 0
        self._deleting = False
        self.watcher.directoryChanged.connect(lambda _: self._poll())
        self._ticks_since_scan = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(poll_ms)

    # Layout

    def _build(self):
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
        self.latest.toggled.connect(lambda on: on and self.select_latest())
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

    def _build_stage(self):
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
        self.background = Background()
        self.hearing = Background(skip_stale=True)
        self.panels = PanelStack(self)
        self.buttons["save"].clicked.connect(self.files.save)

    def _open_if_empty(self):
        if self.current is None:
            self.files.choose()

    def _build_strips(self):
        """Make the strips under the picture: agent line, notes, changes, replay and the seek rail."""
        self.task = AgentLine()
        self.task.go.connect(self.follow_agent)
        self.task.stay.connect(self.continue_here)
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
        color = self.palette().link().color().name()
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
                                   (SOFT, self.palette().link().color().name()))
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

    def resizeEvent(self, event):
        if event is not None:
            super().resizeEvent(event)
        self.panels.fit()

    # Background work

    def run_job(self, channel: str, work: Callable[[], object], then: Callable[[object], None]) -> None:
        """Queue work; within a channel only the newest request runs and answers."""
        def failed(message):
            if channel == "frame":
                self.player.stepping = None
            self.show_message(message[:200])

        jobs = self._comparisons if channel == "changes" else self.decoder
        jobs.call(channel, work, then, failed)

    # Versions

    def _watch_folder(self):
        folder = self.session.folder
        if str(folder) not in self.watcher.directories() and folder.is_dir():
            self.watcher.addPath(str(folder))

    @staticmethod
    def _read_versions(folder: Path, viewed: Optional[str]) -> dict[str, Path]:
        try:
            return session_files(folder, viewed) if folder.is_dir() else {}
        except (OSError, ValueError):
            return {}

    def _tick(self):
        """Follow notes every tick and back up a working file watcher every seven ticks."""
        if self._deleting:
            return
        self._ticks_since_scan += 1
        if self._ticks_since_scan >= 7 or str(self.session.folder) not in self.watcher.directories():
            self._poll()
        else:
            self._sync_activity()

    def _poll(self):
        """Coalesce watcher bursts while a directory scan runs off the UI thread."""
        if self._deleting:
            return
        if self._scanning:
            self._rescan = True
            return
        self._ticks_since_scan = 0
        self._watch_folder()
        folder, viewed = self.session.folder, self.session.viewed
        epoch = self._revision_epoch
        self._scanning = True

        def finish(files):
            self._scanning = False
            if (epoch, folder, viewed) == (self._revision_epoch, self.session.folder, self.session.viewed):
                if isinstance(files, str):
                    self.show_message(files)
                else:
                    self._apply_versions(files)
            if self._rescan:
                self._rescan = False
                self._poll()

        read = self._read_versions
        self._scans.call("versions", lambda: read(folder, viewed), finish, finish)

    def refresh(self):
        """Apply an explicit refresh immediately and discard earlier poll results."""
        self._revision_epoch += 1
        self._watch_folder()
        self._apply_versions(self._read_versions(self.session.folder, self.session.viewed))

    def _apply_versions(self, files: dict[str, Path]):
        ids = list(files)
        if ids != [item["id"] for item in self.items]:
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
        self._sync_activity()

    def _sync_activity(self):
        self.task.follow(self.session)
        self.change_panel.load_history()
        self.note_panel.sync()

    def draw_rail(self):
        times = self.player.frame_times()
        rail = self.seek
        rail.duration = (self.meta or {}).get("duration") or 0.0
        rail.notes = [(times[f], note["status"]) for note in self.note_panel.notes
                      if (f := self.note_panel.note_frame(note)) is not None and 0 <= f < len(times)]
        rail.range = tuple(times[f] if f is not None and f < len(times) else None for f in self.player.range)
        shown = not self.change_panel.isHidden() and self.change_panel.changes
        rail.changes = [(c["start"], c["end"], c["area"] in BROAD) for c in self.change_panel.changes] if shown else []
        rail.update()

    def _cancel_version_replies(self):
        """Discard late results from the old video without interrupting pending writes."""
        self.change_panel.delay.stop()
        self._comparisons.cancel("changes")
        self.hearing.cancel("loudness")
        for channel in ("load", "answered", "frame", "ahead"):
            self.decoder.cancel(channel)
        for channel in ("notes", "add", "decision"):
            self.background.cancel(channel)

    def _clear(self):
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

    def select_latest(self):
        if self.items:
            self.select(len(self.items) - 1)

    def select(self, index: int, at: Optional[float] = None):
        """Show version `index` at `at` seconds, or at the current moment."""
        item = self.items[index]
        self.versions.setCurrentIndex(index)
        if self.current and self.current["id"] == item["id"]:
            if at is not None:
                self.player.go_to_time(at)
            return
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

    def _loaded(self, result):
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
        return {revision_key(item["path"]): index for index, item in enumerate(self.items)}

    def pick_version(self, index: int):
        """Follow new renders only when the user picks the newest version."""
        if 0 <= index < len(self.items):
            self.latest.setChecked(index == len(self.items) - 1)
            self.select(index)

    def step_version(self, delta: int):
        if not self.items or self.current is None:
            return
        index = max(0, min(len(self.items) - 1, self.versions.currentIndex() + delta))
        self.pick_version(index)

    def show_in_library(self, category: str, title: str, key: str):
        self.panels.toggle("library")
        self.panels["library"].show_item(category, title, key)

    def version_index(self, revision: Optional[str]) -> Optional[int]:
        return next((i for i, item in enumerate(self.items) if item["id"] == revision), None)

    def cycle_version(self, direction: int):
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

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = [url for url in event.mimeData().urls() if url.isLocalFile()]
        if urls:
            self.files.open(urls[0].toLocalFile())

    def event(self, event):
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

    def show_transport(self, shown: bool):
        """Show the playback controls, or give their room to the open panel, within one repaint."""
        if self.full.active:
            return  # There they come and go with the pointer.
        if self.transport.isHidden() == shown:
            self.review.setVisible(shown)
            self.transport.setVisible(shown)
            layout: Any = self.layout()
            layout.activate()
            self.resizeEvent(None)
            if shown and self.note_panel.writing:
                self.note_panel.comment.setFocus()

    def _register(self, folder: Path):
        """Follow project files on screen and keep the workspace open to agent reports."""
        self.viewing.close()
        # The workspace's own folder too: looking at another project must not stop the agent's versions there.
        for watched in {Path(folder).resolve(), self.session.base.resolve() / "output/live"}:
            try:
                self.viewing.enter_context(presence.listener(watched))
            except OSError:
                pass  # Without it the agent's progress just does not appear live.
        self.viewing.enter_context(file_activity.watch(Path(folder)))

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
            self.show_project(self.session.show(folder, None))
        else:
            self.refresh()
        return True

    def _unload_project(self):
        self._revision_epoch += 1
        if self.comparison.followers:
            self.comparison.end()
        self.items, self.player.at = [], 0.0
        for path in self.watcher.directories():
            self.watcher.removePath(path)
        self.versions.clear()
        self._clear()

    def delete_current(self, request, finished):
        """Release open files before moving them and reopen the edit if deletion fails."""
        if not self.close_strips():
            finished("Save or cancel the note first.")
            return
        self._deleting = True
        self._unload_project()
        self.viewing.close()
        readers = (self.decoder, self._comparisons, self.hearing, self._scans, self.panels["projects"].early)

        def remove():
            # Windows cannot move a video while a worker still has it open.
            for reader in readers:
                if not reader.pool.waitForDone(5000):
                    raise ValueError("Project files are still in use. Try again shortly.")
            return self.session.execute(request)

        def done(result):
            self._deleting = False
            self._register(self.session.folder)
            self.refresh()
            finished(result)

        self.background.call("delete_project", remove, done, done)

    def show_project(self, result):
        """Another project is now watched: start over with its versions."""
        self._register(self.session.folder)
        self.panels.mark_open()
        self._unload_project()
        self.refresh()
        after = {True: " New versions go here.", False: " The agent goes on in its own edit."}
        self.show_message(f"Opened {result.get('name', 'project')}." + after.get(result.get("destination"), ""))
        self.setFocus()

    def request(self, request: dict, done, failed=None, *, channel=None):
        """Run a session command in the background, keeping only the latest reply per channel."""
        self.background.call(channel or request["action"], lambda: self.session.execute(request),
                             done, failed or self.show_message)

    def follow_agent(self):
        self.request(dict(action="follow_agent"), self.show_project, channel="switch")

    def continue_here(self):
        self.request(dict(action="continue_here"), self.show_project, channel="switch")

    def toggle_on_top(self):
        pin = Qt.WindowType.WindowStaysOnTopHint
        on = not bool(self.windowFlags() & pin)
        # `setWindowFlag` would replace the native window, which then loses the keyboard and can end up behind others.
        handle = self.windowHandle()
        handle.setFlag(pin, on)
        self.overrideWindowFlags(handle.flags())
        self.setWindowTitle("ClipFlow - on top" if on else "ClipFlow")
        covers = " Make it smaller to see the others." if self.isMaximized() else ""
        self.show_message(f"Always above other windows.{covers} Ctrl+T releases." if on else "No longer on top.")

    def show_message(self, text: str):
        self.status.setText(text)
        self.full.say(text)

        def clear():
            if self.status.text() == text:  # A newer message stays its own five seconds.
                self.status.setText("")

        QTimer.singleShot(5000, clear)

    def keyPressEvent(self, event):
        mods, repeat = event.modifiers(), event.isAutoRepeat()
        latin = latin_key(event)
        if self.keyboard.handle_key(event.key(), mods, repeat) or (
                latin is not None and latin != event.key() and self.keyboard.handle_key(latin, mods, repeat)):
            event.accept()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.updates is not None:
            self.updates.shutdown()
        self.meta = None
        for follower in self.comparison.followers:
            follower.stop()
        self.full.leave()  # Gives the pointer back.
        self.timer.stop()
        self.watcher.blockSignals(True)
        self._revision_epoch += 1
        self._rescan = False
        self._scans.close()
        self.player.stop()
        self.panels.stop("settings", "projects")
        self.change_panel.delay.stop()
        self._comparisons.close(2000)
        self.decoder.close(2000)
        self.background.close()
        self.hearing.close()
        self.panels.stop("library")
        self.viewing.close()
        super().closeEvent(event)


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
