"""Show live revisions in a cross-platform Qt window with sound and exact frame stepping."""

import bisect
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import (
    QEvent,
    QFileSystemWatcher,
    QKeyCombination,
    QPoint,
    QSize,
    QStandardPaths,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
)
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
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
from clipflow.live.feedback import answered
from clipflow.live.player_service import ReviewSession
from clipflow.live.reasons import reasons
from clipflow.live.soundtrack import loudness, placed_sounds
from clipflow.live.version_changes import changes_between
from clipflow.live.versions import file_name, save_copy, session_files
from clipflow.live.window.panels.changes_panel import BROAD, ChangePanel
from clipflow.live.window.panels.compare import Comparison
from clipflow.live.window.panels.library_panel import LibraryPanel
from clipflow.live.window.panels.media_preview import SystemAudioOutput
from clipflow.live.window.panels.notes import CHANGE, NotePanel, Rail, version_label
from clipflow.live.window.panels.projects_panel import ProjectsPanel
from clipflow.live.window.panels.replay import Replay
from clipflow.live.window.panels.settings_panel import SettingsPanel
from clipflow.live.window.panels.sketch_panel import SketchPad
from clipflow.live.window.playback import VideoFeed, app_icon, quiet_ffmpeg
from clipflow.live.window.screen import (
    AgentLine,
    Done,
    Job,
    Screen,
    SpeedButton,
    UpwardComboBox,
    bgr_image,
    make_label,
    picture_box,
)
from clipflow.live.window.shortcuts import HELP_NOTE, KEYS, SHIFT_SHARE, SHORTCUTS, latin_key
from clipflow.live.window.widgets import (
    AMBER,
    BLUE,
    DIM,
    FONT,
    GREEN,
    MENU,
    STYLE,
    TEXT,
    Background,
    HelpPanel,
    icon,
)

UNLIT = "border-bottom: 2px solid transparent;"  # As tall as the lit icon, so the top bar never moves.


class LiveWindow(QWidget):
    """Follow one live folder: newest revisions, the session line and the agent's last marker."""

    def __init__(self, folder: Path, tmp: Path, base: Optional[Path] = None, poll_ms: int = 700):
        super().__init__()
        self.session = ReviewSession(folder, tmp, base=base)
        self.viewing = ExitStack()
        self._register(folder)
        self.items: list[dict] = []
        self.current: Optional[dict] = None
        self.meta: Optional[dict] = None
        self.frame = 0
        self.settling: Optional[int] = None
        self.opening: Optional[tuple[int, bool]] = None  # (ms, playing) to apply once a new file has loaded.
        self.loading = False
        self.stepping: Optional[int] = None  # A frame being decoded; playback position must not override it.
        self.seq = 0
        self.save_folder = ""  # Where the last video was saved.
        self.at = 0.0  # Kept across versions so a new render opens at the same moment.
        self.cue: Optional[dict] = None
        self.range: list[Optional[int]] = [None, None]  # In/Out frames.
        self.looping = False
        self.note_rows: list[dict] = []
        self.notes_stamp = None
        self.note_target = None
        self.carry: Optional[tuple[float, float, bool]] = None  # Range and loop carried to another version.
        self.jump_at: Optional[float] = None
        self.compare_id: Optional[int] = None
        self.loops = QTimer()
        self.loops.setInterval(15)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)  # One decoder at a time; newer requests make older ones skip.
        self.done = Done()
        self.done.finished.connect(self._finished)
        self.pending: dict[int, tuple[str, Callable[[object], None]]] = {}
        self.channels: dict[str, int] = {}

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
        self._start_player()
        self._start_watching(poll_ms)
        self._bind_keys()
        self.refresh()

    def _start_player(self):
        """Connect the video, sound and speed of the main picture."""
        self.media = QMediaPlayer(self)
        self.audio = SystemAudioOutput(self)
        self.audio.setVolume(0.5)
        self.media.setAudioOutput(self.audio)
        self.sink = QVideoSink(self)
        self.media.setVideoSink(self.sink)
        self.speed.changed.connect(self.media.setPlaybackRate)
        self.video_pool = QThreadPool()
        self.video_pool.setMaxThreadCount(4)  # One conversion per picture at a time.
        self.feed = VideoFeed(self.sink, lambda: picture_box(self.view), self.video_pool)
        self.feed.ready.connect(self.view.show_video)
        self.media.positionChanged.connect(self._position)
        self.media.durationChanged.connect(self._duration)
        self.media.playbackStateChanged.connect(self._state)
        self.media.mediaStatusChanged.connect(self._status)
        self.media.errorOccurred.connect(self._failed)

    def _start_watching(self, poll_ms: int):
        """Follow new files in the live folder and keep the loop range playing."""
        self.watcher = QFileSystemWatcher(self)
        self.watcher.directoryChanged.connect(lambda _: self.refresh())
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(poll_ms)  # Watchers miss some network and rename events; polling is the fallback.
        self.loops.timeout.connect(self._loop_tick)

    def _bind_keys(self):
        """Bind the player's shortcuts and keep buttons from taking the keyboard."""
        self.shortcuts: list[tuple[QShortcut, bool]] = []
        for key, mods, repeat, always in SHORTCUTS:
            shortcut = QShortcut(QKeySequence(QKeyCombination(mods, key)), self)
            shortcut.setAutoRepeat(repeat)
            shortcut.activated.connect(lambda k=key, m=mods: self.handle_key(k, m))
            self.shortcuts.append((shortcut, always))
        for widget in [w for kind in (QPushButton, QCheckBox, QComboBox, QSlider) for w in self.findChildren(kind)]:
            if not any(panel.isAncestorOf(widget) for panel in self.panels.values()):
                widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Keys stay with the player.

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
        root.addLayout(top)
        root.addWidget(self.stage, 1)
        root.addWidget(self.note_panel)
        root.addWidget(self.change_panel)
        root.addWidget(self.replay.panel)
        root.addWidget(self.task)
        self.transport = QWidget()  # Hidden while a panel covers the picture these controls are for.
        controls = QVBoxLayout(self.transport)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(4)
        seek_row = QHBoxLayout()
        seek_row.setContentsMargins(12, 0, 12, 0)
        seek_row.addWidget(self.seek)
        controls.addLayout(seek_row)
        controls.addLayout(bottom)
        root.addWidget(self.transport)

    def _build_top(self) -> QHBoxLayout:
        """Make the status line and the buttons that open panels."""
        top = QHBoxLayout()
        top.setContentsMargins(12, 4, 12, 4)
        top.addWidget(make_label("> clipflow", GREEN))
        self.status = make_label("", DIM)
        top.addWidget(self.status, 1)
        self.latest = QCheckBox("latest")
        self.latest.setChecked(True)
        self.latest.setToolTip("Follow new renders")
        self.latest.toggled.connect(lambda on: on and self.select_latest())
        self.notes = QPushButton("notes 0")
        self.notes.setToolTip("Review comments (N)")
        self.notes.clicked.connect(self.toggle_notes)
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
        self.hearing = Background()  # Reads the sound for the rail, so frames and notes do not wait for it.
        self.panels = dict(
            projects=ProjectsPanel(self.stage, self.session, self.background, self._switched),
            settings=SettingsPanel(self.stage, self.session, self.background),
            library=LibraryPanel(self.stage, self.session, self.background),
            help=HelpPanel(self.stage, KEYS, HELP_NOTE),
        )
        self.help = self.panels["help"]
        self.buttons["save"].clicked.connect(lambda: self.save_video())
        self.panels["settings"].notify = self.show_message
        self.panels["settings"].formatted = self._format_picked
        self.panels["library"].revision = lambda: self.current and self.current["id"]
        self.panels["library"].moment = self._note_moment
        self.panels["library"].attach.connect(self.attach_item)
        for name, panel in self.panels.items():
            self.buttons[name].clicked.connect(lambda _=False, key=name: self.toggle_panel(key))
            panel.closed.connect(self.setFocus)
            panel.closed.connect(self._mark_open)

    def _build_strips(self):
        """Make the strips under the picture: agent line, notes, changes, replay and the seek rail."""
        self.task = AgentLine()
        self.task.go.connect(self.follow_agent)
        self.task.stay.connect(self.continue_here)
        self.note_panel = NotePanel()
        self.note_panel.save.connect(self.save_comment)
        self.note_panel.browse.connect(lambda: self.toggle_panel("library"))
        self.note_panel.decide.connect(self.decide)
        self.note_panel.finished.toggled.connect(lambda _: self._draw_rail())
        self.note_panel.original.connect(self.open_original)
        self.note_panel.compare.connect(self.compare_note)
        self.note_panel.dismissed.connect(self.close_notes)
        self.sketch = SketchPad(self)
        self.replay = Replay(self)
        self.change_panel = ChangePanel()
        self.change_panel.picked.connect(self._change_picked)
        self.change_panel.wanted.connect(self.show_in_library)
        self.change_panel.dismissed.connect(self.toggle_changes)
        self.change_rows: Optional[list] = None
        self.change_panel.opened.connect(self.replay.go)
        self.answered_in: dict[str, str] = {}  # Note id -> the revision whose publish answered it.
        self.seek = Rail()
        self.seek.setEnabled(False)
        self.seek.sliderMoved.connect(self._scrub)
        self.seek.to_agent.connect(self.go_to_time)
        self.seek.to_sound.connect(self.go_to_time)
        self.seek.setContentsMargins(12, 0, 12, 0)

    def _build_controls(self) -> QHBoxLayout:
        """Make the playback row."""
        bottom = QHBoxLayout()
        bottom.setContentsMargins(12, 0, 12, 8)
        self.play = QPushButton("play")
        self.play.setStyleSheet(f"color: {GREEN};")
        self.play.clicked.connect(self.toggle_play)
        self.restart = QPushButton("|<")
        self.restart.setToolTip("Play from the beginning (Home)")
        self.restart.clicked.connect(self.restart_play)
        self.clock = make_label("00:00.00", DIM)
        self.counter = make_label("F0/0", DIM)
        self.format = QPushButton()
        self.format.setToolTip("Size and frame rate of this version. Click to change them for the next one.")
        self.format.setCursor(Qt.CursorShape.PointingHandCursor)
        self.format.clicked.connect(self._offer_formats)
        self.format.hide()
        self.wanted = dict(size=None, fps=None)  # A picked format that no version has yet.
        self.versions = UpwardComboBox()
        self.versions.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.versions.setMinimumWidth(120)  # A long name must not widen the window.
        self.versions.activated.connect(self._picked)
        self.compare = QPushButton("compare")
        self.compare.setToolTip("Several versions side by side (C)")
        self.compare.clicked.connect(self.comparison.toggle)
        self.changes_button = QPushButton("changes")
        self.changes_button.setToolTip("What changed in each version, and what the agent did for it (D)")
        self.changes_button.clicked.connect(self.toggle_changes)
        self.loop = QPushButton("loop")
        self.loop.setToolTip("Loop the [ ] range (L)")
        self.loop.clicked.connect(self.toggle_loop)
        self.mark = QPushButton("note")
        self.mark.setStyleSheet(f"color: {BLUE};")
        self.mark.setToolTip("Comment on this frame or range (M)")
        self.mark.clicked.connect(self.write_note)
        self.mute = QPushButton("mute")
        self.mute.clicked.connect(self.toggle_mute)
        self.speed = SpeedButton()
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(50)
        self.volume.setFixedWidth(80)
        self.volume.valueChanged.connect(lambda v: self.audio.setVolume(v / 100))
        for widget in (self.play, self.restart, self.clock, self.counter, self.format):
            bottom.addWidget(widget)
        bottom.addWidget(self.versions, 1)
        bottom.addWidget(self.compare)
        bottom.addWidget(self.changes_button)
        for widget in (self.mute, self.volume, self.speed, self.loop, self.mark):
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
        self.seq += 1
        self.channels[channel] = seq = self.seq
        self.pending[seq] = (channel, then)
        self.pool.start(Job(seq, lambda: self.channels[channel], work, self.done))

    def _finished(self, seq: int, result: object):
        channel, then = self.pending.pop(seq, (None, None))
        if then is None or self.channels.get(channel) != seq:
            return
        if isinstance(result, Exception):
            if channel == "frame":
                self.stepping = None
            self.show_message(str(result)[:200] or type(result).__name__)
            return
        then(result)

    # Revisions

    def refresh(self):
        """Reread revisions, the session line and the current marker. Cheap enough to poll."""
        folder = self.session.folder
        if folder.is_dir() and str(folder) not in self.watcher.directories():
            self.watcher.addPath(str(folder))
        try:
            files = session_files(folder, self.session.viewed) if folder.is_dir() else {}
        except (OSError, ValueError):
            files = {}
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
        self._load_history()
        self._read_marker()
        self._sync_notes()

    def _notes(self, notes: list, select: Optional[int] = None):
        self.note_rows = notes
        waiting = sum(1 for note in notes if note.get("status") != "resolved")
        self.notes.setText(f"notes {waiting}")
        self.notes.setStyleSheet(f"color: {TEXT if waiting else '#464D50'};")
        self.note_panel.current_revision = self.current and self.current["id"]
        versions = {item["id"]: index for index, item in enumerate(self.items)}
        self.note_panel.update_notes(notes, versions, select)
        self._show_answers()
        self._draw_rail()

    def _sync_notes(self):
        """Reload notes when the store changes, for example after an agent reply."""
        if not self.meta or self.current is None:
            return
        try:
            stamp = (self.session.folder / ".feedback.sqlite3").stat().st_mtime_ns
        except OSError:
            stamp = None
        if stamp == self.notes_stamp:
            return
        self.notes_stamp = stamp
        revision = self.current["id"]
        self.background.call("notes", lambda: self.session.execute(dict(action="notes", revision=revision)),
                             lambda result: self._notes(result["notes"]), self.show_message)
        folder, viewed = self.session.folder, self.session.viewed
        self.run_job("answered", lambda: answered(folder, viewed), self._answered)

    def _answered(self, found: dict):
        self.answered_in = found
        self._show_answers()
        if self.change_panel.answers:
            self.changes_button.setStyleSheet(f"color: {CHANGE};")

    def note_frame(self, note: dict) -> Optional[int]:
        if self.current and note["revision"] == self.current["id"]:
            return note["frame"]
        if note.get("suggestion"):
            return note["suggestion"]["frame"]
        return None

    def _draw_rail(self):
        times = self.frame_times()
        rail = self.seek
        rail.duration = (self.meta or {}).get("duration") or 0.0
        rail.cuts = [times[f] for f in (self.meta or {}).get("cuts") or [] if f < len(times)]
        rail.notes = [(times[f], note["status"]) for note in self.note_panel.notes
                      if (f := self.note_frame(note)) is not None and 0 <= f < len(times)]
        rail.range = tuple(times[f] if f is not None and f < len(times) else None for f in self.range)
        rail.agent = self.cue["seconds"] if self.cue and 0 <= self.cue["seconds"] < rail.duration else None
        shown = not self.change_panel.isHidden() and self.change_rows
        rail.changes = [(c["start"], c["end"], c["area"] in BROAD) for c in self.change_rows] if shown else []
        rail.update()

    def _clear(self):
        self.current = self.meta = None
        self.media.stop()
        self.media.setSource(QUrl())
        self.view.frame = None
        self.view.show_still(None)
        self.seek.setEnabled(False)
        self.seek.show_levels(())
        self.seek.show_sounds([])
        self.counter.setText("F0/0")
        self.clear_range()
        self._notes([])
        self.status.setText("Waiting for renders")
        self.format.hide()
        self.wanted = dict(size=None, fps=None)

    def select_latest(self):
        if self.items:
            self.select(len(self.items) - 1)

    def select(self, index: int, at: Optional[float] = None):
        """Show version `index` at `at` seconds, or at the current moment."""
        item = self.items[index]
        self.versions.setCurrentIndex(index)
        if self.current and self.current["id"] == item["id"]:
            if at is not None:
                self.go_to_time(at)
            return
        if self.opening is not None:
            pass  # The previous version has not opened yet: keep the moment it was opened at.
        elif self.current and self.meta:
            # Paused or stepped, the moment is the shown frame's own time, so the next version lands on it exactly.
            times = self.frame_times()
            frame = max(0, min(len(times) - 1, self.frame))
            shown = times[frame] if times and not self._playing() else self.media.position() / 1000
            # A shorter version clamps the moment to its last frame. Unless the user moved since, keep the
            # moment they were at, so passing through a short version does not lose it.
            end = self.frame_times()[-1] if self.frame_times() else 0.0
            if not (self.at > end and abs(shown - end) < 0.1):
                self.at = shown
        if at is not None:
            self.at = at
        paused = not self._playing()
        self.jump_at = self.at if paused and (self.current or at is not None) else None
        if self.note_panel.writing:
            self.close_notes()
        self.clear_range(keep_carry=True)
        playing = self._playing()
        self.current, self.meta, self.cue, self.stepping = item, None, None, None
        self.notes_stamp = None
        self.view.show_still(None)
        self.view.hint = "loading..."
        self._settle(int(self.at * 1000) if self.at > 0 else None)
        if not self.seek.isSliderDown():
            # The rail goes to the new moment at once, not after the version has opened.
            self.seek.blockSignals(True)
            self.seek.setValue(int(self.at * 1000))
            self.seek.blockSignals(False)
        # A seek or play() sent before the file has opened can be dropped, and playback then starts near 0;
        # _status repeats both once the media reports it is loaded.
        self.opening, self.loading = (int(self.at * 1000), playing), False
        self.media.setSource(QUrl.fromLocalFile(str(item["path"])))
        self.media.setPosition(int(self.at * 1000))
        if not playing:
            self.media.pause()  # Paused media still shows its first decoded frame.
        try:
            item["marker"] = self.session.folder / f".agent-{live_activity.revision_key(item['path'])}.json"
        except OSError:
            item["marker"] = None
        revision = item["id"]
        self.run_job("load", lambda: self.session.execute(dict(action="load", revision=revision)), self._loaded)

    def _loaded(self, result):
        self.meta = result
        if self.comparison.followers:
            self.comparison.label()
        self.wanted = result["wanted"]
        self._show_format()
        self.seek.setEnabled(True)
        if self.carry:
            first, last, looping = self.carry
            self.carry = None
            self.range = [self.frame_at(first), self.frame_at(last)]
            self.show_message(f"IN F{self.range[0]}  OUT F{self.range[1]}")
            if looping:
                self.looping = True
                self.loop.setText("looping")
                self.loops.start()
        if self.compare_id is not None:
            match = next((n for n in result.get("notes") or [] if n["id"] == self.compare_id), None)
            self.compare_id = None
            if match and match.get("suggestion"):
                self.jump_at = self.frame_times()[match["suggestion"]["frame"]]
                self.show_message("Possible match. Verify the shot.")
            else:
                self.show_message("Same time only. No clear match.")
        self._notes(result.get("notes") or [])
        self._load_changes()
        path = self.current["path"]
        self.seek.show_sounds([])
        self.hearing.call("loudness", lambda: loudness(path), self.seek.show_levels, self.show_message)
        self.hearing.call("sounds", lambda: placed_sounds(path), self.seek.show_sounds, self.show_message)
        try:
            self.notes_stamp = (self.session.folder / ".feedback.sqlite3").stat().st_mtime_ns
        except OSError:
            self.notes_stamp = None
        if self.jump_at is not None and not self._playing():
            self.show_frame(self.frame_at(self.jump_at))
        self.jump_at = None  # Play pressed while the version opened: the paused jump no longer applies.
        self._position(self.media.position())

    # Changes

    def _load_changes(self):
        """Compare the shown version's saved plan with the previous version's, off the UI thread."""
        if self.current is None:
            return
        paths = [item["path"] for item in self.items]
        index = next((i for i, item in enumerate(self.items) if item["id"] == self.current["id"]), -1)
        self.change_rows = None
        self.change_panel.comparing(index)
        folder, viewed, path = self.session.folder, self.session.viewed, self.current["path"]

        def work():
            said = reasons(folder, viewed).get(live_activity.revision_key(path), [])
            return index, changes_between(paths, index), said, answered(folder, viewed)

        self.run_job("changes", work, self._changes)

    def _load_history(self):
        if not self.change_panel.isHidden():
            self.change_panel.follow(self.session.folder, self.session.viewed, self.version_keys(), self.run_job)

    def _changes(self, result):
        index, found, said, self.answered_in = result
        rows = self.change_rows = found["changes"]
        self.change_panel.show_changes(rows, index, index - 1 if index > 0 else None, found["method"])
        self.change_panel.show_reasons(said)
        self._show_answers()
        self.changes_button.setStyleSheet(f"color: {CHANGE};" if rows or said or self.change_panel.answers else "")
        self._draw_rail()

    def _show_answers(self):
        """List the notes this version answered, at their spot in this version when it can be found."""
        if self.current is None:
            return
        times = self.frame_times()
        answers = []
        for note in self.note_rows:
            if self.answered_in.get(note["id"]) != self.current["id"]:
                continue
            frame = self.note_frame(note)
            seconds = times[frame] if frame is not None and 0 <= frame < len(times) else None
            answers.append(dict(seconds=seconds, text=note["text"], status=note["status"], reply=note["reply"]))
        self.change_panel.show_answers(answers)

    def toggle_changes(self):
        if self.change_panel.isHidden():
            self.change_panel.show()
            self._load_history()
        else:
            self.change_panel.hide()
            self.setFocus()
        self._draw_rail()

    def version_keys(self) -> dict[str, int]:
        return {live_activity.revision_key(item["path"]): index for index, item in enumerate(self.items)}

    def _change_picked(self, seconds: float):
        if self.meta:
            self.go_to_time(seconds)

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

    def _read_marker(self):
        path = self.current and self.current.get("marker")
        cue = None
        if path:
            try:
                cue = json.loads(Path(path).read_text(encoding="utf8"))
            except (OSError, ValueError):
                cue = None
        self.cue = cue
        self._update_point()
        self._draw_rail()

    # Time and frames

    def frame_times(self) -> list[float]:
        meta = self.meta or {}
        if meta.get("times"):
            return meta["times"]
        fps, count = meta.get("fps") or 1, meta.get("count") or 0
        return [i / fps for i in range(count)]

    def frame_at(self, seconds: float) -> int:
        times = self.frame_times()
        if not times:
            return 0
        return max(0, min(len(times) - 1, bisect.bisect_right(times, seconds + 1e-6) - 1))

    def _duration(self, ms: int):
        self.seek.blockSignals(True)
        self.seek.setRange(0, max(0, ms))
        if self.settling is not None:
            self.seek.setValue(self.settling)  # A new range must not drag the handle to the start.
        self.seek.blockSignals(False)

    def _settle(self, ms: Optional[int]):
        """Hold the rail and frame counter at `ms` until the newly opened version reaches it."""
        self.settling = ms
        if ms is not None:
            QTimer.singleShot(3000, lambda: self.settling == ms and self._settle(None))

    def _position(self, ms: int):
        if self.settling is not None:
            if abs(ms - self.settling) > 80:
                return  # A freshly opened file reports 0 before it seeks; that is not a real position.
            self.settling = None
        if self.view.still is None and self.stepping is None:
            self.frame = self.frame_at(ms / 1000)
        if not self.seek.isSliderDown():
            times = self.frame_times()
            if not self._playing() and times and self.meta:
                # Paused, the rail sits on the shown frame's time, not the decoder's nearby position.
                ms = int(times[max(0, min(len(times) - 1, self.frame))] * 1000)
            self.seek.blockSignals(True)
            self.seek.setValue(ms)
            self.seek.blockSignals(False)
        self._show_clock()
        self._update_point()

    def frame_clock(self, index: int) -> str:
        """Format hh:mm:ss:ff, where ff counts frames inside the current second."""
        times = self.frame_times()
        if not times:
            return "00:00:00:00"
        whole = int(times[index] + 1e-7)
        first = self.frame_at(whole + 1e-7)
        if times[first] < whole - 1e-7:
            first += 1
        return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}:{index - first:02d}"

    def _show_clock(self):
        if self.meta is None and self.current is not None:
            return  # Keep the last reading while the next version opens instead of flashing F0/0.
        self.clock.setText(self.frame_clock(self.frame))
        self.counter.setText(f"F{self.frame}/{(self.meta or {}).get('count', 0)}")
        if self.comparison.followers:
            self.view.counter = self.counter.text()
            self.view.update()
            self.comparison.sync()

    def _update_point(self):
        cue = self.cue
        point = None
        if cue and cue.get("point") and len(cue["point"]) == 2 and self.meta:
            shown = self.frame_times()[self.frame] if self.view.still is not None else self.media.position() / 1000
            if abs(shown - float(cue["seconds"])) < 0.25:
                point = tuple(cue["point"])
        if point != self.view.point:
            self.view.point = point
            self.view.update()

    def _playing(self) -> bool:
        """Whether playback runs, or will resume once the version being opened has loaded."""
        if self.opening is not None:
            return self.opening[1]
        return self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def _scrub(self, ms: int):
        if self.opening is not None:
            self.opening = (ms, self.opening[1])
        self._settle(None)
        self.stepping = None
        self.view.show_still(None)
        self.media.setPosition(ms)

    def go_to_time(self, seconds: float):
        self.show_frame(self.frame_at(seconds))

    def step(self, delta: int):
        if not self.meta:
            return
        self.media.pause()
        times = self.frame_times()
        if times:
            self.at = times[max(0, min(len(times) - 1, self.frame + delta))]  # The user picked a new moment.
        self.show_frame(self.frame + delta)

    def jump_cut(self, direction: int):
        cuts = (self.meta or {}).get("cuts") or []
        if direction < 0:
            target = next((c for c in reversed(cuts) if c < self.frame), 0)
        else:
            target = next((c for c in cuts if c > self.frame), None)
        if target is None or (direction < 0 and target == self.frame):
            self.show_message("No more known cuts.")
            return
        self.step(target - self.frame)

    def show_frame(self, index: int):
        """Decode the exact frame by timestamp; playback resumes from it."""
        times = self.frame_times()
        if not times or self.current is None:
            return
        index = max(0, min(len(times) - 1, index))
        self.frame = self.stepping = index
        self._settle(int(times[index] * 1000))  # The rail goes straight to the stepped frame.
        if not self.seek.isSliderDown():
            self.seek.blockSignals(True)
            self.seek.setValue(int(times[index] * 1000))
            self.seek.blockSignals(False)
        self._show_clock()
        item = self.current

        def decode():
            clock, _ = self.session.load(item["id"], item["path"])
            return bgr_image(clock.pixels(index))

        def shown(image):
            # Play, a scrub or a newer step clears `stepping`; a late frame must not pull playback back.
            if self.current is item and self.stepping == index:
                self.stepping = None
                self.view.show_still(image)
                self.media.setPosition(int(times[index] * 1000))
                self._update_point()

        self.run_job("frame", decode, shown)

    # Controls

    def toggle_play(self):
        if self.current is None:
            return
        if self.opening is not None:
            self.opening = (self.opening[0], not self.opening[1])
            return
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
            return
        if self.view.still is not None or self.stepping is not None:
            self.media.setPosition(int(self.frame_times()[self.frame] * 1000))
            self.view.show_still(None)
        self.stepping = None
        self.media.play()

    def restart_play(self):
        if self.current is None:
            return
        self.stepping = None
        self._settle(None)
        self.view.show_still(None)
        self.media.setPosition(0)
        self.media.play()

    def toggle_mute(self):
        self.audio.setMuted(not self.audio.isMuted())
        self.mute.setStyleSheet(f"color: {AMBER if self.audio.isMuted() else TEXT};")
        self.mute.setText("muted" if self.audio.isMuted() else "mute")

    # Notes, range, loop

    def set_range(self, edge: int):
        if not self.meta:
            return
        self.step(0)
        self.range[edge] = self.frame
        start, end = self.range
        if start is not None and end is not None and end < start:
            self.range = [end, start]
        start, end = self.range
        self.show_message(f"IN F{'-' if start is None else start}  OUT F{'-' if end is None else end}")
        self._draw_rail()

    def clear_range(self, keep_carry: bool = False):
        self.loops.stop()
        self.range = [None, None]
        self.looping = False
        self.loop.setText("loop")
        if not keep_carry:
            self.carry = None
        self._draw_rail()

    def toggle_loop(self):
        if not self.meta:
            return
        if self.looping:
            self.looping = False
            self.loop.setText("loop")
            self.loops.stop()
            return
        if None in self.range:
            self.show_message("Set a range with [ and ] first.")
            return
        self.looping = True
        self.loop.setText("looping")
        self.loops.start()
        self._restart_loop()

    def _restart_loop(self):
        self.stepping = None
        self._settle(None)
        self.view.show_still(None)
        self.media.setPosition(int(self.frame_times()[self.range[0]] * 1000))
        self.media.play()

    def _loop_tick(self):
        playing = self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if self.looping and self.meta and None not in self.range and playing:
            if self.frame_at(self.media.position() / 1000) > self.range[1]:
                self._restart_loop()

    def toggle_notes(self):
        if not self.note_panel.isHidden() and not self.note_panel.writing:
            self.close_notes()
        else:
            self.show_notes()

    def show_notes(self):
        if not self.meta or self.note_panel.writing:
            return
        self.latest.setChecked(False)
        self.note_panel.current_revision = self.current["id"]
        self.note_panel.open_list()

    def write_note(self):
        if not self.meta or self.note_panel.writing:
            return
        self.latest.setChecked(False)
        self.step(0)
        first = last = self.frame
        if None not in self.range:
            first, last = self.range
        self.note_target = (self.current, first, last)
        self.versions.setEnabled(False)
        self.note_panel.open_editor(f"{version_label(self.versions.currentIndex())}  F{first}-{last}")

    def _note_moment(self) -> str:
        """Where a note started now would go, such as "F12" or "F12-30"; empty without a video or inside a note."""
        if not self.meta or self.note_panel.writing:
            return ""
        return f"F{self.range[0]}-{self.range[1]}" if None not in self.range else f"F{self.frame}"

    def attach_item(self, title: str, request: str):
        """Attach a Library item to the note being written, or to a new one on this frame."""
        if not self.meta:
            self.show_message("Open a version first.")
            return
        self.toggle_panel("library")
        self.write_note()
        self.note_panel.attach(title, request)

    def show_in_library(self, category: str, title: str, key: str):
        self.toggle_panel("library")
        self.panels["library"].show_item(category, title, key)

    def close_notes(self):
        self.note_panel.close_panel()
        self.versions.setEnabled(True)
        self.setFocus()

    def save_comment(self, text: str):
        if not self.note_target:
            return
        if not text.strip():
            self.note_panel.body.setText("Enter a comment before saving.")
            return
        item, first, last = self.note_target
        if item is not self.current:
            self.note_panel.body.setText("Version changed. Recheck the spot.")
            return
        request = dict(action="add", revision=item["id"], frame=first, end=last, text=text.strip(),
                       sketch=self.sketch.result())

        def saved(result):
            self.close_notes()
            self._notes(result["notes"])
            self.show_message("Saved. The agent reads it at its next review." if self.session.agent_elsewhere() is None else
                              "Saved. The agent works in another edit; it reads this once it works here again.")

        self.background.call("add", lambda: self.session.execute(request), saved, self.note_panel.body.setText)

    def decide(self, note: dict):
        status = "pending" if note["status"] == "resolved" else "resolved"
        request = dict(action="decision", revision=self.current["id"], id=note["id"], version=note["version"],
                       status=status)
        self.background.call("decision", lambda: self.session.execute(request),
                             lambda result: self._notes(result["notes"], note["id"]), self.show_message)

    def version_index(self, revision: Optional[str]) -> Optional[int]:
        return next((i for i, item in enumerate(self.items) if item["id"] == revision), None)

    def open_original(self, note: dict):
        index = self.version_index(note["revision"])
        if index is not None:
            self.media.pause()
            self.latest.setChecked(False)
            self.select(index, (note.get("sketch") or note)["seconds"])

    def compare_note(self, note: dict):
        self.media.pause()
        last = len(self.items) - 1
        if note["revision"] == self.current["id"] and self.versions.currentIndex() == last:
            self.show_message("Already on the latest version.")
        elif note["revision"] == self.current["id"]:
            self.compare_id = note["id"]
            self.select(last, note["seconds"])
        elif note.get("suggestion"):
            self.step(note["suggestion"]["frame"] - self.frame)
        else:
            self.show_message("No clear match. Open the original.")

    def move_note(self, direction: int):
        options = [(abs(at - self.frame), at, note["id"]) for note in self.note_panel.notes
                   if (at := self.note_frame(note)) is not None and (at - self.frame) * direction > 0]
        if not options:
            self.show_message("No more notes this way. N lists all.")
            return
        _, at, key = min(options)
        self.step(at - self.frame)
        self.show_notes()
        self.note_panel.select_id(key)

    def cycle_version(self, direction: int):
        """Go to the next (1) or previous (-1) version at the same moment, wrapping around the list."""
        if len(self.items) < 2 or not self.meta:
            return
        index = self.versions.currentIndex()
        target = (index + direction) % len(self.items)
        if None not in self.range:
            times = self.frame_times()
            self.carry = (times[self.range[0]], times[self.range[1]], self.looping)
        self.latest.setChecked(target == len(self.items) - 1)
        self.select(target)

    def open_dialog(self):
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
        self.media.pause()
        self.latest.setChecked(True)
        self.status.setText("Preparing video...")
        request = dict(action="open", path=path, folder=self.session.folder)

        def opened(result):
            self.show_message(f"Opened {result['opened']}")
            self.refresh()

        self.background.call("open", lambda: self.session.execute(request), opened, self.show_message)

    def save_video(self):
        """Copy the version on screen, unchanged, to where the user wants it."""
        if self.current is None:
            self.show_message("No version to save yet.")
            return
        path = self.current["path"]
        name = file_name(f"{self.session.title()} {version_label(self.version_index(self.current['id']))}")
        if target := self.ask_target(name):
            self.background.call("save", lambda: save_copy(path, Path(target)),
                                 lambda saved: self.show_message(f"Saved {saved}"), self.show_message)

    def ask_target(self, name: str) -> str:
        """Ask where to save a video; an empty answer means the user cancelled."""
        folder = self.save_folder or QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MoviesLocation)
        dialog = QFileDialog(self, "Save video", folder, "MP4 video (*.mp4)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("mp4")  # Set here, so the overwrite question sees the final name.
        dialog.selectFile(name)
        if not dialog.exec():
            return ""
        self.save_folder = dialog.directory().absolutePath()
        return dialog.selectedFiles()[0]

    # Size and frame rate

    def _show_format(self):
        size, rate = edit_format.text(self.meta["size"]), f"{self.meta['fps']:g}"
        if self.wanted["size"]:
            size += f" \u2192 {edit_format.text(self.wanted['size'])}"
        if self.wanted["fps"]:
            rate += f" \u2192 {self.wanted['fps']}"
        self.format.setText(f"{size} {rate}fps")
        self.format.setStyleSheet(f"color: {AMBER if any(self.wanted.values()) else DIM};")
        self.format.show()

    def format_menu(self) -> QMenu:
        """List sizes of the same shape, the shapes that need new framing and frame rates."""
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

    def _offer_formats(self):
        if self.meta:
            menu = self.format_menu()
            menu.exec(self.format.mapToGlobal(QPoint(0, -menu.sizeHint().height())))

    def pick_format(self, **picked):
        """Ask for the next version in another `size` or `fps`. Versions that exist stay as they are."""
        self.background.call("format", lambda: self.session.execute(dict(action="format", **picked)), self._format_picked,
                             self.show_message)

    def _format_picked(self, result: dict):
        """Show a format picked under the picture or in Settings."""
        self.wanted = result["wanted"]
        if self.meta:
            self._show_format()
        size, rate = self.wanted["size"], self.wanted["fps"]
        words = " ".join([edit_format.text(size)] * bool(size) + [f"{rate}fps"] * bool(rate))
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

    def toggle_panel(self, name: str):
        panel = self.panels[name]
        if not panel.isHidden():
            panel.hide()
            self.setFocus()
            self._mark_open()
            return
        for other in self.panels.values():
            other.hide()
        self.media.pause()
        self._show_transport(False)
        panel.open()
        self._mark_open()

    def _show_transport(self, shown: bool):
        """Show the playback controls, or give their room to the open panel, within one repaint."""
        if self.transport.isHidden() == shown:
            self.transport.setVisible(shown)
            self.layout().setContentsMargins(0, 0, 0, 0 if shown else 10)  # Keeps the agent line off the edge.
            self.layout().activate()
            self.resizeEvent(None)

    def _mark_open(self):
        """Light the icon of the open panel; player keys pause while a panel has the keyboard."""
        free = all(panel.isHidden() for panel in self.panels.values())
        self._show_transport(free)
        for shortcut, always in getattr(self, "shortcuts", []):
            shortcut.setEnabled(always or free)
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

    def _switched(self, result):
        """Another project is now watched: start over with its versions."""
        self._register(self.session.folder)
        self._mark_open()
        self.items, self.current, self.meta, self.at = [], None, None, 0.0
        for path in self.watcher.directories():
            self.watcher.removePath(path)
        self.versions.clear()
        self._clear()
        self.refresh()
        after = {True: " New versions go here.", False: " The agent goes on in its own edit."}
        self.show_message(f"Opened {result.get('name', 'project')}." + after.get(result.get("destination"), ""))
        self.setFocus()

    def follow_agent(self):
        self.background.call("switch", lambda: self.session.execute(dict(action="follow_agent")), self._switched,
                             self.show_message)

    def continue_here(self):
        self.background.call("switch", lambda: self.session.execute(dict(action="continue_here")), self._switched,
                             self.show_message)

    def toggle_on_top(self):
        on = not bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on)
        self.show()
        self.show_message("Always on top. Ctrl+T releases." if on else "No longer on top.")

    def toggle_help(self):
        self.toggle_panel("help")

    def show_message(self, text: str):
        self.status.setText(text)

        def clear():
            if self.status.text() == text:  # A newer message stays its own five seconds.
                self.status.setText("")

        QTimer.singleShot(5000, clear)

    def _state(self, state):
        self.play.setText("pause" if state == QMediaPlayer.PlaybackState.PlayingState else "play")
        if state != QMediaPlayer.PlaybackState.StoppedState:
            self.comparison.sync()

    def _status(self, status):
        if status == QMediaPlayer.MediaStatus.LoadingMedia:
            self.loading = True
        # setSource reports LoadedMedia for the old file first; only the load that follows LoadingMedia counts.
        if status == QMediaPlayer.MediaStatus.LoadedMedia and self.opening is not None and self.loading:
            ms, playing = self.opening
            self.opening, self.loading = None, False
            if self.stepping is None:
                self.media.setPosition(ms)
            if playing:
                self.media.play()
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.at = 0.0

    def _failed(self, error, text):
        self.view.hint = "Cannot play this file. " + (text or "Try an H.264 MP4 or another version.")
        self.view.frame = None
        self.view.update()

    def keyPressEvent(self, event):
        mods, repeat = event.modifiers(), event.isAutoRepeat()
        latin = latin_key(event)
        if self.handle_key(event.key(), mods, repeat) or (
                latin is not None and latin != event.key() and self.handle_key(latin, mods, repeat)):
            event.accept()
        else:
            super().keyPressEvent(event)

    def handle_key(self, key: int, mods, repeat: bool = False) -> bool:
        """Act on one key press; `False` leaves it to the focused widget.

        Args:
            repeat: The key is held down; toggles ignore repeats.
        """
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        free = all(panel.isHidden() for panel in self.panels.values())
        shortcuts = {Qt.Key.Key_P: "projects", Qt.Key.Key_Comma: "settings", Qt.Key.Key_L: "library"}
        if ctrl and key in shortcuts:
            self.toggle_panel(shortcuts[key])
        elif ctrl and key == Qt.Key.Key_T:
            self.toggle_on_top()
        elif key == Qt.Key.Key_F1 or (key in (Qt.Key.Key_H, Qt.Key.Key_Question) and not self.note_panel.writing
                                      and (free or not self.help.isHidden())):
            if not repeat:
                self.toggle_help()
        elif not free:
            return False  # Panels own the keyboard while open.
        elif key == Qt.Key.Key_Escape:
            self._escape()
        elif self.note_panel.writing:
            return False  # The comment box owns the keyboard.
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            pass  # Never click a focused button by accident.
        else:
            shift, alt = bool(mods & Qt.KeyboardModifier.ShiftModifier), bool(mods & Qt.KeyboardModifier.AltModifier)
            return (self._player_key(key, ctrl, shift, alt, repeat)
                    or bool(self.meta) and self._version_key(key, ctrl, shift, alt, repeat))
        return True

    def _escape(self):
        """Close the topmost open strip, or drop the range when none is open."""
        if not self.note_panel.isHidden():
            self.close_notes()
        elif not self.change_panel.isHidden():
            self.toggle_changes()
        elif not self.replay.panel.isHidden():
            self.replay.toggle()
        else:
            self.clear_range()

    def _player_key(self, key: int, ctrl: bool, shift: bool, alt: bool, repeat: bool) -> bool:
        """Act on keys that work before a version has finished opening."""
        once = {}  # A held key counts once.
        if not ctrl:
            once = {Qt.Key.Key_C: self.comparison.add if shift else self.comparison.toggle,
                    Qt.Key.Key_W: self.comparison.toggle_wipe}
        once[Qt.Key.Key_D] = self.toggle_changes
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not self.replay.panel.isHidden() and not (ctrl or alt or shift):
            if not repeat:
                self.replay.move(-1 if key == Qt.Key.Key_Left else 1)
        elif ctrl and key == Qt.Key.Key_O:
            self.open_dialog()
        elif ctrl and key == Qt.Key.Key_S:
            if not repeat:
                self.save_video()
        elif key in once:
            if not repeat:
                once[key]()
        elif key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3, Qt.Key.Key_4):
            if self.comparison.followers:
                self.comparison.focus(key - Qt.Key.Key_1)
        elif key == Qt.Key.Key_Space:
            self.toggle_play()
        elif key == Qt.Key.Key_Home:
            self.restart_play()
        elif key in (Qt.Key.Key_Less, Qt.Key.Key_Greater):
            self.speed.step(-1 if key == Qt.Key.Key_Less else 1)
        else:
            return False
        return True

    def _version_key(self, key: int, ctrl: bool, shift: bool, alt: bool, repeat: bool) -> bool:
        """Act on keys that need the frames of the version on screen."""
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            direction = -1 if key == Qt.Key.Key_Left else 1
            if alt:
                self.jump_cut(direction)
            elif ctrl:
                self.step(self.frame_at(self.frame_times()[self.frame] + direction) - self.frame)
            else:
                # Shift moves a share of the clip, so long and short clips both cross in twenty presses.
                share = max(1, round(len(self.frame_times()) * SHIFT_SHARE)) if shift else 1
                self.step(direction * share)
        elif key == Qt.Key.Key_End:
            self.step(len(self.frame_times()) - 1 - self.frame)
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.move_note(-1 if key == Qt.Key.Key_Up else 1)
        elif key == Qt.Key.Key_M:
            self.write_note()
        elif key == Qt.Key.Key_N:
            self.toggle_notes()
        elif key == Qt.Key.Key_R and not ctrl:
            if not repeat:
                self.replay.toggle()
        elif key == Qt.Key.Key_L:
            self.toggle_loop()
        elif key == Qt.Key.Key_BracketLeft:
            self.set_range(0)
        elif key == Qt.Key.Key_BracketRight:
            self.set_range(1)
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.view.set_zoom(self.view.zoom * 1.25)
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self.view.set_zoom(max(1.0, self.view.zoom / 1.25))
        elif key == Qt.Key.Key_0:
            self.view.reset_zoom()
        elif key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            self.step_version(-1 if key == Qt.Key.Key_PageUp else 1)
        else:
            return False
        return True

    def closeEvent(self, event):
        for follower in self.comparison.followers:
            follower.stop()
        self.timer.stop()
        self.loops.stop()
        self.panels["settings"].stop()
        self.panels["projects"].stop()
        self.media.stop()
        self.pool.clear()
        self.video_pool.clear()
        self.pool.waitForDone(2000)
        self.background.close()
        self.hearing.close()
        self.panels["library"].stop()
        self.viewing.close()
        super().closeEvent(event)


def run(folder: Path, base: Optional[Path] = None) -> int:
    """Open the Qt player on `folder` and block until the window closes."""
    import tempfile

    import cv2

    # Converting 60 pictures a second on every core took three cores away from renders running beside the player.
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
    app.setWindowIcon(app_icon())
    with tempfile.TemporaryDirectory(prefix="clipflow-live-") as tmp:
        window = LiveWindow(folder, Path(tmp), base=base)
        window.show()
        print(f"ClipFlow  |  Watching {folder}", flush=True)
        return app.exec()
