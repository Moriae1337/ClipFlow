"""Show live revisions in a cross-platform Qt window with sound and exact frame stepping."""

import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import (
    QEvent,
    QFileSystemWatcher,
    QPoint,
    QSize,
    QStandardPaths,
    Qt,
    QTimer,
)
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from clipflow.live import activity as live_activity
from clipflow.live import edit_format
from clipflow.live.player_service import ReviewSession
from clipflow.live.soundtrack import loudness
from clipflow.live.versions import file_name, save_copy, session_files
from clipflow.live.window.fullscreen import FullScreen
from clipflow.live.window.keyboard import HELP_NOTE, KEYS, Keyboard, latin_key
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
from clipflow.live.window.widgets import (
    AMBER,
    BLUE,
    DIM,
    FONT,
    GREEN,
    MENU,
    SOFT,
    STYLE,
    Background,
    HelpPanel,
    PlaybackButton,
    icon,
    label,
)
from clipflow.setup import settings

UNLIT = "border-bottom: 2px solid transparent;"  # As tall as the lit icon, so the top bar never moves.


class _Panels(dict):
    """Create each overlay once, on first use or while playback is idle."""

    def __init__(self, window):
        super().__init__()
        self.window = window

    def __missing__(self, name):
        w = self.window
        if name == "projects":
            from clipflow.live.window.panels.projects_panel import ProjectsPanel

            panel = ProjectsPanel(w.stage, w.session, w.background, w.show_project)
        elif name == "settings":
            from clipflow.live.window.panels.settings_panel import SettingsPanel

            panel = SettingsPanel(w.stage, w.session, w.background)
            panel.notify = w.show_message
            panel.formatted = w.format_picked
        elif name == "library":
            from clipflow.live.window.panels.library_panel import LibraryPanel

            panel = LibraryPanel(w.stage, w.session, w.background)
            panel.revision = lambda: w.current and w.current["id"]
            panel.moment = w.note_panel.moment
            panel.attach.connect(w.note_panel.attach_item)
        elif name == "help":
            panel = HelpPanel(w.stage, KEYS, HELP_NOTE)
        else:
            raise KeyError(name)
        panel.closed.connect(w.setFocus)
        panel.closed.connect(w.mark_open)
        self[name] = panel
        return panel


class LiveWindow(QWidget):
    """Follow one live folder: newest revisions and the session line.

    Attributes:
        current: The version on screen (`id`, `path`, `name`); `meta` stays `None` until it has opened.
        items: Every version in the folder, oldest first.
    """

    def __init__(self, folder: Path, tmp: Path, base: Optional[Path] = None, poll_ms: int = 700):
        super().__init__()
        self.session = ReviewSession(folder, tmp, base=base)
        self.viewing = ExitStack()
        self._register(folder)
        self.items: list[dict] = []
        self.current: Optional[dict] = None
        self.meta: Optional[dict] = None
        self.cut_mode = settings.chosen("CLIPFLOW_CUT_MARKERS", settings.current("CLIPFLOW_CUT_MARKERS")) or "0"
        self._visible_cut_mode = "all" if self.cut_mode == "0" else self.cut_mode
        self.player = Player(self)
        self.save_folder = ""
        self.keyboard = Keyboard(self)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.decoder = Background(skip_stale=True)
        # Comparing two videos can take seconds and must never queue ahead of a seek.
        self._comparisons = Background(skip_stale=True)

        self.setObjectName("root")
        self.setWindowIcon(app_icon())
        self.setWindowTitle("ClipFlow")
        self.setStyleSheet(STYLE)
        font = QFont()
        font.setFamilies(FONT)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.setFont(font)
        self.resize(1100, 720)
        self._build()
        self.player.connect_view()
        self._start_watching(poll_ms)
        self.keyboard.bind()
        self.refresh()

    def _start_watching(self, poll_ms: int):
        """Follow new files in the live folder."""
        self.watcher = QFileSystemWatcher(self)
        self._scans = Background()  # Settings and directory scans can both wait on external resources.
        self._scanning = False
        self._rescan = False
        self._revision_epoch = 0
        self.watcher.directoryChanged.connect(lambda _: self._poll())
        self.preload = QTimer(self)
        self.preload.timeout.connect(self._prepare_panel)
        self.preload.start(650)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(poll_ms)  # Watchers miss some network and rename events; polling is the fallback.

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
        self.transport.setStyleSheet("#transport { background: #0B0D0E; }")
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
                          ("settings", "Settings: folders, models and tools (Ctrl+,)"),
                          ("library", "Library: this edit's shots, effects and sounds (Ctrl+L)"),
                          ("help", "Keys and help (F1)"),
                          ("save", "Save the version on screen as an MP4 file (Ctrl+S)")):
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
        self.hearing = Background()  # Rail analysis must not delay frames or notes.
        self.panels = _Panels(self)
        self.help = self.panels["help"]
        self.buttons["save"].clicked.connect(self.save_video)
        for name in ("projects", "settings", "library", "help"):
            self.buttons[name].clicked.connect(lambda _=False, key=name: self.toggle_panel(key))
            if name != "help":
                self.buttons[name].installEventFilter(self)

    def _prepare_panel(self):
        """Start one panel at a time after the player is ready and paused."""
        if not self.isVisible() or self.player.playing() or (self.current and not self.meta):
            return
        for name in ("settings", "projects", "library"):
            if name not in self.panels:
                self.panels[name].ahead.start(0)
                return
        self.preload.stop()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Enter and not self.player.playing():
            for name in ("projects", "settings", "library"):
                if watched is self.buttons[name] and name not in self.panels:
                    self.panels[name].ahead.start(0)
                    break
        return super().eventFilter(watched, event)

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
        self.play = PlaybackButton("play", "pause", ("Play", "Pause"), "Space", (GREEN, GREEN))
        self.play.clicked.connect(self.player.toggle_play)
        self.restart = QPushButton("|<")
        self.restart.setToolTip("Play from the beginning (Home)")
        self.restart.clicked.connect(self.player.restart_play)
        self.clock = label("00:00.00", DIM)
        self.counter = label("F0/0", DIM)
        self.format = QPushButton()
        self.format.setToolTip("Size and frame rate of this version. Click to change them for the next one.")
        self.format.setCursor(Qt.CursorShape.PointingHandCursor)
        self.format.clicked.connect(self.offer_format)
        self.format.hide()
        self.versions = UpwardComboBox()
        self.versions.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.versions.setMinimumWidth(120)  # A long name must not widen the window.
        self.versions.activated.connect(self._picked)
        self.compare = QPushButton("compare")
        self.compare.setToolTip("Several versions side by side (C)")
        self.compare.clicked.connect(self.comparison.toggle)
        self.changes_button = QPushButton("changes")
        self.changes_button.setToolTip("What changed in each version, and what the agent did for it (D)")
        self.changes_button.clicked.connect(self.change_panel.toggle)
        self.loop = PlaybackButton("loop", "loop", ("Loop the [ ] range", "Stop looping"), "L")
        self.loop.clicked.connect(self.player.toggle_loop)
        self.cuts_button = QPushButton("cuts")
        self.cuts_button.setCheckable(True)
        self.cuts_button.setChecked(self.cut_mode != "0")
        self.cuts_button.setAccessibleName("Show cut markers")
        self.cuts_button.setToolTip("K: show or hide cut markers. Shift+K: all or exact cuts only.")
        self.cuts_button.setStyleSheet(
            f"QPushButton {{ {UNLIT} }} QPushButton:checked {{ color: {GREEN}; border-bottom: 2px solid {GREEN}; }}"
        )
        self.cuts_button.clicked.connect(self._toggle_cuts)
        self.mark = QPushButton("note")
        self.mark.setStyleSheet(f"color: {BLUE};")
        self.mark.setToolTip("Comment on this frame or range (M)")
        self.mark.clicked.connect(self.note_panel.write_note)
        self.full_button = QPushButton()
        self.full_button.setIcon(icon("fullscreen"))
        self.full_button.setIconSize(QSize(15, 15))
        self.full_button.setToolTip("Full screen (F)")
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
        widget: QWidget
        for widget in (self.play, self.restart, self.clock):
            bottom.addWidget(widget)
        self.clock.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.edit_controls = QWidget()
        editing = QHBoxLayout(self.edit_controls)
        editing.setContentsMargins(0, 0, 0, 0)
        editing.addWidget(self.counter)
        editing.addWidget(self.format)
        editing.addWidget(self.versions, 1)
        editing.addWidget(self.compare)
        editing.addWidget(self.changes_button)
        bottom.addWidget(self.edit_controls, 1)
        for widget in (self.mute, self.volume, self.speed, self.loop, self.cuts_button, self.mark, self.full_button):
            bottom.addWidget(widget)
        return bottom

    def resizeEvent(self, event):
        if event is not None:
            super().resizeEvent(event)
        for panel in self.panels.values():
            if not panel.isHidden():
                panel.setGeometry(self.stage.rect())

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

    def _poll(self):
        """Coalesce watcher bursts while a directory scan runs off the UI thread."""
        if self._scanning:
            self._rescan = True
            return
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
        self.task.follow(self.session)
        self.change_panel.load_history()
        self.note_panel.sync()

    def draw_rail(self):
        times = self.player.frame_times()
        rail = self.seek
        meta = self.meta or {}
        rail.duration = meta.get("duration") or 0.0
        cuts = [] if self.cut_mode == "0" else meta.get("cuts") or []
        rail.show_cuts([times[f] for f in cuts if 0 < f < len(times)], meta.get("estimated", False))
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
        self.show_format(result["wanted"])
        self.seek.setEnabled(True)
        notes = result.get("notes") or []
        self.player.restore_range()
        self.note_panel.show_rows(notes)
        self.change_panel.load()
        path = self.current["path"]
        self.hearing.call("loudness", lambda: loudness(path), self.seek.show_levels, self.show_message)
        self._detect_cuts()
        self.note_panel.stamp = self.note_panel.store_stamp()
        self.player.show_opened()
        self.full.say(self.versions.currentText())

    def _toggle_cuts(self, checked: bool):
        mode = self._visible_cut_mode if checked else "0"
        self.set_cut_markers(mode)

    def switch_cut_mode(self):
        """Switch between all cuts and exact cuts only."""
        self.set_cut_markers("all" if self._visible_cut_mode == "exact" else "exact")

    def set_cut_markers(self, mode: str):
        """Apply and save the cut marker display mode."""
        self.cut_mode = mode
        self.cuts_button.setChecked(mode != "0")
        if mode != "0":
            self._visible_cut_mode = mode
        if self.meta and self.meta.get("estimated") and mode != "all":
            self.meta.update(cuts=[], estimated=False)
        self.draw_rail()
        self._detect_cuts()
        label = {"all": "all", "exact": "exact only", "0": "off"}[mode]
        self.show_message(f"Cut markers: {label}")
        if not settings.outside().get("CLIPFLOW_CUT_MARKERS"):
            try:
                settings.save("CLIPFLOW_CUT_MARKERS", mode)
            except (OSError, ValueError) as error:
                self.show_message(f"Could not save cut marker preference. {error}")

    def _detect_cuts(self):
        result = self.meta
        if self.cut_mode != "all" or not self.current or not result or result["cuts_known"]:
            return
        revision, path = self.current["id"], self.current["path"]

        def cancelled():
            return self.meta is not result or self.cut_mode != "all"

        def detect():
            if cancelled():
                return []
            clock, _ = self.session.load(revision, path)
            return clock.detect_cuts(cancelled)

        def show(cuts):
            if cuts and not cancelled():
                result.update(cuts=cuts, estimated=True)
                self.draw_rail()

        self.hearing.call("cuts", detect, show, lambda _: None)

    def version_keys(self) -> dict[str, int]:
        return {live_activity.revision_key(item["path"]): index for index, item in enumerate(self.items)}

    def _picked(self, index: int):
        if 0 <= index < len(self.items):
            self.latest.setChecked(index == len(self.items) - 1)
            self.select(index)

    def step_version(self, delta: int):
        if not self.items or self.current is None:
            return
        index = max(0, min(len(self.items) - 1, self.versions.currentIndex() + delta))
        self.latest.setChecked(index == len(self.items) - 1)
        self.select(index)

    def show_in_library(self, category: str, title: str, key: str):
        self.toggle_panel("library")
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
        self.latest.setChecked(target == len(self.items) - 1)
        self.select(target)

    def choose_video(self):
        if self.note_panel.writing:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open a video", "",
                                              "Video (*.mp4 *.m4v *.mov *.mkv *.webm *.avi)")
        if path:
            self.open_video(path)

    def open_video(self, path: str, confirm: bool = True):
        if self.note_panel.writing:
            return
        if self.items and confirm:
            answer = QMessageBox.question(
                self, "ClipFlow",
                "Open this video as a new V0? The agent continues from it. "
                "The current versions and notes stay in Projects.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.player.media.pause()
        self.latest.setChecked(True)
        self.status.setText("Preparing video...")
        request = dict(action="open", path=path, folder=self.session.folder)

        def opened(result):
            self.show_message(f"Opened {result['opened']}")
            self.refresh()

        self.request(request, opened)

    def save_video(self):
        """Copy the version on screen, unchanged, to where the user wants it."""
        if self.current is None:
            self.show_message("No version to save yet.")
            return
        path = self.current["path"]
        version = version_label(self.version_index(self.current["id"]))
        name = file_name(f"{self.session.title()} {version}")
        if target := self.ask_target(name):
            self.background.call("save", lambda: save_copy(path, Path(target)),
                                        lambda saved: self.show_message(f"Saved {saved}"), self.show_message)

    def ask_target(self, name: str) -> str:
        """Ask where to save a video; an empty answer means the user cancelled."""
        preferred = settings.current("CLIPFLOW_EXPORT_DIR")
        folder = preferred if preferred and Path(preferred).is_dir() else self.save_folder
        folder = folder or QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MoviesLocation)
        dialog = QFileDialog(self, "Save video", folder, "MP4 video (*.mp4)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("mp4")  # Set here, so the overwrite question sees the final name.
        dialog.selectFile(name)
        if not dialog.exec():
            return ""
        self.save_folder = dialog.directory().absolutePath()
        return dialog.selectedFiles()[0]

    def show_format(self, wanted: dict):
        assert self.meta is not None
        self.wanted = wanted
        size, rate = edit_format.text(self.meta["size"]), f"{self.meta['fps']:g}"
        if wanted["size"]:
            size += f" \u2192 {edit_format.text(wanted['size'])}"
        if wanted["fps"]:
            rate += f" \u2192 {wanted['fps']}"
        self.format.setText(f"{size} {rate}fps")
        self.format.setStyleSheet(f"color: {AMBER if any(wanted.values()) else DIM};")
        self.format.show()

    def format_menu(self) -> QMenu:
        """List sizes of the same shape, the shapes that need new framing and frame rates."""
        assert self.meta is not None
        menu = QMenu(self)
        menu.setStyleSheet(MENU)
        same, others = edit_format.offers(self.meta["size"])
        now = self.wanted["fps"] or round(self.meta["fps"])
        groups = (
            ("Next version", "size", [(size, f"{edit_format.text(size)}  {name}") for size, name in same]),
            ("Reframe every shot", "size", [(size, f"{edit_format.text(size)}  {name}") for size, name in others]),
            ("Frames per second", "fps", [(rate, f"{rate} fps") for rate in sorted({*edit_format.RATES, now})]),
        )
        marked = dict(size=self.wanted["size"] or self.meta["size"], fps=now)
        for title, key, rows in groups:
            menu.addSeparator()
            menu.addAction(title).setEnabled(False)  # The style draws section titles as plain lines.
            for value, name in rows:
                action = menu.addAction(name)
                action.setCheckable(True)
                action.setChecked(value == marked[key])
                action.triggered.connect(lambda _=False, key=key, value=value: self.pick_format(**{key: value}))
        return menu

    def offer_format(self):
        if self.meta:
            menu = self.format_menu()
            menu.exec(self.format.mapToGlobal(QPoint(0, -menu.sizeHint().height())))

    def pick_format(self, **picked):
        """Ask for the next version in another `size` or `fps`. Versions that exist stay as they are."""
        self.request(dict(action="format", **picked), self.format_picked)

    def format_picked(self, result: dict):
        """Show a format picked for the next version."""
        if self.meta:
            self.show_format(result["wanted"])
        size, rate = result["wanted"]["size"], result["wanted"]["fps"]
        words = " ".join(part for part in (edit_format.text(size) if size else "", f"{rate}fps" if rate else "") if part)
        if not words:
            text = "The edit keeps its format."
        elif result["reframe"]:
            text = f"The agent has a note to reframe every shot for {words}."
        else:
            text = f"The next version will be {words}."
        if words and not result["working"]:
            text += " Ask the agent to continue."
        self.show_message(text)
        self.refresh()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = [url for url in event.mimeData().urls() if url.isLocalFile()]
        if urls:
            self.open_video(urls[0].toLocalFile())

    def event(self, event):
        # Tab normally moves keyboard focus; here it walks through the versions.
        if (event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab)
                and not self.note_panel.writing and all(p.isHidden() for p in self.panels.values())):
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

    def toggle_panel(self, name: str):
        panel = self.panels[name]
        if not panel.isHidden():
            panel.hide()
            self.setFocus()
            self.mark_open()
            return
        self.full.leave()  # Panels cover the picture in this window.
        for other in self.panels.values():
            other.hide()
        self.player.media.pause()
        self._show_transport(False)
        panel.open()
        self.mark_open()

    def _show_transport(self, shown: bool):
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

    def mark_open(self):
        """Light the icon of the open panel; player keys pause while a panel has the keyboard."""
        free = all(panel.isHidden() for panel in self.panels.values())
        self._show_transport(free)
        self.keyboard.enable(free)
        for name, button in self.buttons.items():
            shown = name in self.panels and not self.panels[name].isHidden()
            button.setStyleSheet(f"background: #1E2326; border-bottom: 2px solid {GREEN};" if shown else UNLIT)

    def _register(self, folder: Path):
        """Let MCP calls report agent activity into the folder on screen, as long as the window shows it."""
        self.viewing.close()
        from clipflow.live import activity as live_windows

        # The workspace's own folder too: looking at another project must not stop the agent's versions there.
        for watched in {Path(folder).resolve(), self.session.base.resolve() / "output/live"}:
            try:
                self.viewing.enter_context(live_windows.listener(watched))
            except OSError:
                pass  # Without it the agent's progress just does not appear live.

    def show_project(self, result):
        """Another project is now watched: start over with its versions."""
        self._register(self.session.folder)
        self.mark_open()
        self.items, self.player.at = [], 0.0
        for path in self.watcher.directories():
            self.watcher.removePath(path)
        self.versions.clear()
        self._clear()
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

    def toggle_help(self):
        self.toggle_panel("help")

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
        self.meta = None
        for follower in self.comparison.followers:
            follower.stop()
        self.full.leave()  # Gives the pointer back.
        self.preload.stop()
        self.timer.stop()
        self.watcher.blockSignals(True)
        self._revision_epoch += 1
        self._rescan = False
        self._scans.close()
        self.player.stop()
        for name in ("settings", "projects"):
            if name in self.panels:
                self.panels[name].stop()
        self.change_panel.delay.stop()
        self._comparisons.close(2000)
        self.decoder.close(2000)
        self.background.close()
        self.hearing.close()
        if "library" in self.panels:
            self.panels["library"].stop()
        self.viewing.close()
        super().closeEvent(event)


def run(folder: Path, base: Optional[Path] = None) -> int:
    """Open the Qt player on `folder` and block until the window closes."""
    import tempfile

    def prepare_video():
        import cv2

        # Leave cores for renders running beside the player.
        cv2.setNumThreads(2)

    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    quiet_ffmpeg()
    if sys.platform == "win32":
        import ctypes

        # Without its own app id Windows groups the window under python.exe and shows Python's icon.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ClipFlow.Player")
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("ClipFlow")
    QApplication.setWindowIcon(app_icon())
    with tempfile.TemporaryDirectory(prefix="clipflow-live-") as tmp:
        window = LiveWindow(folder, Path(tmp), base=base)
        window.hearing.call("opencv", prepare_video, lambda _: None, print)
        window.show()
        print(f"ClipFlow  |  Watching {folder}", flush=True)
        return app.exec()
