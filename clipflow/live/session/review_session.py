"""Serve the player window: the version on screen, its notes and the panels beside it."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

from clipflow.live.edits import projects as live_projects
from clipflow.live.edits.identity import revision_key
from clipflow.live.edits.open_video import open_video
from clipflow.live.edits.versions import current_session, session_files
from clipflow.live.frame_index import FrameIndex
from clipflow.live.review import feedback as live_feedback
from clipflow.live.session.library_requests import LibraryRequests
from clipflow.live.session.project_requests import ProjectRequests
from clipflow.live.session.settings_requests import SettingsRequests
from clipflow.setup import taste


def _navigation(folder, path, clock):
    info = live_feedback.read_navigation(path)
    if not info and folder.name == "live" and folder.parent.name == "output":
        # Recover project links for snapshots created before the navigation sidecar existed.
        for original in (folder.parent / "mcp").glob("project-*/preview.mp4"):
            alias = folder / f".origin-{revision_key(original)}.json"
            if alias.is_file() and not alias.is_symlink() and json.loads(alias.read_text(encoding="utf8")) == revision_key(path):
                info = live_feedback.navigation(original)
                break
    if info.get("frames") != len(clock.times) or abs(info.get("fps", 0) - clock.fps) > 0.001:
        return {}
    return info


class ReviewSession:
    """Limit interactive requests to current snapshots and explicit user imports.

    Attributes:
        viewed: A saved session opened to look at; None follows the agent's session.
    """

    def __init__(self, folder, tmp, base=None, switched=None):
        self.folder = folder
        self.viewed: Optional[str] = None
        self.tmp = tmp
        self.base = Path(base or Path.cwd())
        self.switched = switched
        self.load = lru_cache(maxsize=6)(self._load)  # Compare mode shows up to four versions.
        self.library = library = LibraryRequests(self)
        projects = ProjectRequests(self)
        self.settings = setup = SettingsRequests(self)
        # What the window can ask for. Everything else concerns the version on screen; see `_review`.
        self._actions: dict[str, Callable[[dict], Any]] = {
            "library": library.page,
            "library_card": lambda request: library.card_image(request["item"]),
            "library_stamp": lambda request: library.assets.visual_stamp(request.get("category")),
            "library_motion": lambda request: library.motion(
                request.get("category") or "effects", request["key"], bool(request.get("shot")),
                compact=bool(request.get("compact")), cancelled=request.get("cancelled")),
            "library_item": library.item,
            "shot_image": library.shot_image,
            "settings": lambda r: setup.page(defer_checks=r.get("defer_checks", False)),
            "settings_checks": lambda r: setup.checks(r["settings"]),
            "setting": setup.change,
            "memory_file": lambda _: dict(path=taste.open_file()),
            "api_key": setup.api_key,
            "remove_model": setup.remove_model,
            "move_agent_values": lambda _: setup.move_agent_values(),
            "format": setup.format,
            "open": self._open,
            "projects": lambda _: projects.page(),
            "project_preview": projects.preview,
            "project_details": projects.details,
            "rename_project": projects.rename,
            "delete_project": projects.delete,
            "project_files": projects.files,
            "switch": projects.switch,
            "resume": projects.switch,
            "continue_here": lambda _: self._continue_here(),
            "follow_agent": lambda _: self.show(self.agent_elsewhere() or self.folder, None),
        }

    def _load(self, revision, path):
        clock = FrameIndex(path)
        return clock, _navigation(self.folder, path, clock)

    def title(self) -> str:
        """The name of the edit on screen."""
        return live_projects.title(self.folder, self.viewed) or self.folder.parent.parent.name

    def agent_elsewhere(self) -> Optional[Path]:
        """The Live folder whose current session the agent works in, when another edit is on screen."""
        if self.viewed is not None:
            return None if self.viewed == current_session(self.folder) else self.folder
        shared = self.base.resolve() / "output/live"
        seen = live_projects.agent_seen(shared) if shared != self.folder.resolve() else None
        return shared if live_projects.working(seen) else None

    def show(self, folder: Path, session: Optional[str]) -> dict:
        self.folder, self.viewed = folder, session
        self.load.cache_clear()
        if self.switched:
            self.switched(folder)
        return dict(session=str(folder / ".session.json"), name=self.title())

    def _continue_here(self):
        """Send new versions to the edit on screen, even while the agent works in another one."""
        if self.viewed is not None and self.viewed != current_session(self.folder):
            live_projects.restore(self.folder, self.viewed)
        return dict(self.show(self.folder, None), destination=True)

    def _open(self, request):
        path = open_video(Path(request["path"]), request.get("folder") or self.folder)
        self.viewed = None  # The opened video starts the agent's next session.
        return dict(opened=path.name)

    def _add_note(self, request, clock, info):
        """Save a note on one frame or a range, with an optional drawing."""
        start, end = request["frame"], request.get("end", request["frame"])
        if not 0 <= start <= end < len(clock.pts):
            raise ValueError("Frame outside this cut.")
        sketch = request.get("sketch")
        if sketch:
            if not 0 <= sketch["frame"] < len(clock.pts):
                raise ValueError("Frame outside this cut.")
            sketch = dict(sketch, seconds=clock.times[sketch["frame"]])
        live_feedback.add(self.folder, request["revision"], request["text"], start, end,
                          clock.times[start], clock.times[end], info, session=self.viewed, sketch=sketch)

    def _review(self, request):
        """Load a version or read and change its notes."""
        action, revision = request["action"], request["revision"]
        path = session_files(self.folder, self.viewed).get(revision)
        if not path:
            raise ValueError("This revision is no longer active.")
        clock, info = self.load(revision, path)
        if action == "add":
            self._add_note(request, clock, info)
        elif action == "decision":
            live_feedback.update(self.folder, request["id"], request["version"], request["status"], user=True,
                                 session=self.viewed)
        elif action not in ("load", "notes"):
            raise ValueError("Unknown review command.")
        result = dict(notes=live_feedback.notes(self.folder, info=info, session=self.viewed))
        if action == "load":
            result.update(clock.metadata(), size=clock.size, wanted=self.settings.wanted())
        return result

    def execute(self, request):
        """Run one request of the player window."""
        return self._actions.get(request["action"], self._review)(request)
