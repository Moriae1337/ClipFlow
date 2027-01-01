"""Answer the player window: the version on screen, its notes and the Projects, Library and Settings panels."""

import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

from clipflow.core.workspace import VIDEO_SUFFIXES
from clipflow.live.edits import edit_format, project_files
from clipflow.live.edits import projects as live_projects
from clipflow.live.edits.versions import current_session, materialize, session_files
from clipflow.live.library import library_data, library_previews
from clipflow.live.library.footage import footage
from clipflow.live.library.library_previews import thumbnail
from clipflow.live.media import FrameIndex
from clipflow.live.requirements import requirements
from clipflow.live.review import descriptions as live_descriptions
from clipflow.live.review import feedback as live_feedback
from clipflow.setup import agent_memory, agents, api_keys, features, models, settings


class ReviewSession:
    """Limit interactive requests to current snapshots and explicit user imports.

    Attributes:
        viewed: A saved session opened to look at; None follows the agent's session.
    """

    def __init__(self, folder: Path, tmp: Path, base: Optional[Path] = None) -> None:
        self.folder = folder
        self.viewed: Optional[str] = None
        self.tmp = tmp
        self.base = Path(base or Path.cwd())
        # Compare mode shows up to four versions.
        self.load = lru_cache(maxsize=6)(lambda revision, path: FrameIndex(path, live=True))
        self.library = library = LibraryRequests(self)
        projects = ProjectRequests(self)
        self.settings = setup = SettingsRequests(self)
        # What the window can ask for. Everything else concerns the version on screen; see `_review`.
        self._actions: dict[str, Callable[[dict], Any]] = {
            "library": library.page,
            "library_card": lambda request: library.card_image(request["item"]),
            "library_stamp": lambda request: library.assets.stamp(request["category"]),
            "library_motion": lambda request: library.motion(
                request["category"], request["key"], cancelled=request.get("cancelled")),
            "library_item": library.item,
            "shot_image": library.shot_image,
            "settings": lambda r: setup.page(defer_checks=r.get("defer_checks", False)),
            "settings_checks": lambda r: setup.checks(r["settings"]),
            "setting": setup.change,
            "memory_file": lambda _: dict(path=agent_memory.open_file()),
            "api_key": setup.api_key,
            "remove_model": setup.remove_model,
            "format": setup.format,
            "open": self._open,
            "projects": lambda _: projects.page(),
            "project_preview": projects.preview,
            "project_details": projects.details,
            "rename_project": projects.rename,
            "delete_project": projects.delete,
            "project_files": projects.files,
            "switch": projects.switch,
            "continue_here": lambda _: self._continue_here(),
            "follow_agent": lambda _: self.show(self.agent_elsewhere() or self.folder, None),
        }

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
        """Put an edit on screen. A `session` of None follows the agent's."""
        self.folder, self.viewed = folder, session
        self.load.cache_clear()
        return dict(name=self.title())

    def _continue_here(self) -> dict:
        """Send new versions to the edit on screen, even while the agent works in another one."""
        if self.viewed is not None and self.viewed != current_session(self.folder):
            live_projects.restore(self.folder, self.viewed)
        return dict(self.show(self.folder, None), destination=True)

    def _open(self, request: dict) -> dict:
        path = live_projects.open_video(Path(request["path"]), request.get("folder") or self.folder)
        self.viewed = None  # The opened video starts the agent's next session.
        return dict(opened=path.name)

    def _add_note(self, request: dict, clock: FrameIndex) -> None:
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
                          clock.times[start], clock.times[end], session=self.viewed, sketch=sketch)

    def _review(self, request: dict) -> dict:
        """Load a version or read and change its notes."""
        action, revision = request["action"], request["revision"]
        path = session_files(self.folder, self.viewed).get(revision)
        if not path:
            raise ValueError("This revision is no longer active.")
        clock = self.load(revision, path)
        if action == "add":
            self._add_note(request, clock)
        elif action == "decision":
            live_feedback.update(self.folder, request["id"], request["version"], request["status"], user=True,
                                 session=self.viewed)
        elif action not in ("load", "notes"):
            raise ValueError("Unknown review command.")
        result: dict = dict(notes=live_feedback.notes(self.folder, session=self.viewed))
        if action == "load":
            result.update(clock.metadata(), size=clock.size, wanted=self.settings.wanted())
            if clock.gpu_candidate:
                result["gpu_candidate"] = True
        return result

    def execute(self, request: dict) -> Any:
        """Run one request of the player window."""
        return self._actions.get(request["action"], self._review)(request)


def _trash(path: Path) -> bool:
    """Move a folder to the Recycle Bin or its equivalent and tell whether it went."""
    from PySide6.QtCore import QFile

    return QFile(str(path)).moveToTrash()


class ProjectRequests:
    """Work with the edits of the workspace. Requests can name only an edit that was listed."""

    def __init__(self, session: "ReviewSession") -> None:
        self.session = session
        self.lock = threading.Lock()  # The panel reads ahead on a thread of its own.
        self.listed: dict = {}  # The projects last shown, by folder and session.

    def page(self) -> dict:
        """List every edit, with the one on screen marked."""
        session = self.session
        folder, viewed = session.folder, session.viewed
        with self.lock:
            rows = live_projects.scan(session.base)
            current = str(folder)
            for row in rows:
                row["current"] = row["live"] == current and (
                    row["active"] if viewed is None else row["session"] == viewed)
            if not any(r["current"] for r in rows):
                # The open folder has no finished version yet, or lies outside this workspace.
                name = live_projects.title(folder, viewed)
                versions = len(session_files(folder, viewed)) if folder.is_dir() else 0
                if name or versions:
                    rows.insert(0, dict(name=name or session.title(), live=current, place=current, kind="live",
                                        session=None, active=True, current=True, modified=0, size=0,
                                        versions=versions, to_check=0, waiting=0, agent=None, latest=None))
            self.listed = {(row["live"], row["session"]): row for row in rows}
            return dict(projects=rows, requirements=requirements(probe_only=True))

    def details(self, request: dict) -> dict:
        """Tell where one listed edit stands: its last version and the answered notes, newest first."""
        row = self.listed[request["path"], request.get("session")]
        result: dict[str, Any] = dict(video=None, version=None, why=None, notes=[])
        if row["latest"]:
            try:
                from clipflow.picture.rendering.stream_info import probe_stream

                stream = probe_stream(materialize(Path(row["latest"])))
                top, bottom = map(int, stream["avg_frame_rate"].split("/"))
                result["video"] = dict(width=stream["width"], height=stream["height"], fps=top / bottom,
                                       seconds=float(stream["duration"]))
            except Exception:
                pass  # The rest is still worth showing.
        if row["session"]:
            folder = Path(row["live"])
            order = {key: index for index, key in enumerate(session_files(folder, row["session"]))}
            result.update(version=len(order) - 1 if order else None,
                          why=live_descriptions.read(Path(row["latest"])) if row["latest"] else None)
            result["notes"] = [dict(version=order[note["revision"]], frame=note["frame"], end_frame=note["end_frame"],
                                    text=note["text"], reply=note["reply"])
                               for note in reversed(live_feedback.notes(folder, session=row["session"]))
                               if note["status"] in ("addressed", "needs_review")][:3]
        return result

    def preview(self, request: dict) -> Optional[str]:
        """Read one frame only for a listed project whose latest version still matches."""
        row = self.listed.get((request["path"], request.get("session")))
        if row and row["latest"] and row["latest"] == request["latest"]:
            return str(thumbnail(materialize(Path(row["latest"])), self.session.tmp / "thumbs", width=448))
        return None

    def _find(self, request: dict) -> dict:
        """Find a listed project, so a request can never name another folder."""
        rows = [r for r in self.page()["projects"] if r["live"] == request["path"]]
        key = request.get("session")
        row = next((r for r in rows if (r["session"] == key if key else r["active"])), None)
        if not row:
            raise ValueError("This project is no longer available.")
        return row

    def switch(self, request: dict) -> dict:
        """Open a listed edit. New versions go to it only when the agent is idle."""
        row = self._find(request)
        folder = Path(row["live"])
        session = None if row["active"] else row["session"]
        if session:
            if live_projects.working(live_projects.agent_seen(folder)):
                return dict(self.session.show(folder, session), name=row["name"], destination=False)
            live_projects.restore(folder, session)
            return dict(self.session.show(folder, None), name=row["name"], destination=True)
        return dict(self.session.show(folder, session), name=row["name"])

    def rename(self, request: dict) -> dict:
        """Give one listed edit another name."""
        row = self._find(request)
        name = " ".join(str(request["name"]).split())[:70]
        if not name:
            raise ValueError("Give the project a name.")
        live_projects.change(Path(row["live"]), row["session"], title=name)
        return self.page()

    def files(self, request: dict) -> dict:
        """Preview the exact version paths and optionally check for additional folders."""
        return self._deletion_plan(self._find(request), request.get("files", False))

    def _deletion_plan(self, row: dict, files: bool) -> dict:
        folder = Path(row["live"])
        _, videos, metadata = project_files.deletion_files(folder, row["session"])
        found = (project_files.working_files(folder, row["session"], self.session.base, list(self.listed.values()))
                 if files else None)
        size, versions = project_files.inventory([*(p for p in videos.values() if p.is_file()), *metadata])
        folders = found["paths"] if found else []
        extra, work = project_files.inventory(folders)
        return dict(current=row["current"], videos=list(map(str, videos.values())), metadata=list(map(str, metadata)),
                    size=size, fingerprints=[versions, work], folders=sorted(map(str, folders)),
                    extra=extra, whole=found["whole"] if found else None)

    def delete(self, request: dict) -> dict:
        """Delete an idle edit and detach the player if its reviewed session was removed."""
        row = self._find(request)
        if not row["session"] or request.get("session") != row["session"]:
            raise ValueError("Select a saved project before deleting it.")
        if row["current"] and "expected" not in request:
            raise ValueError("Review the open project before deleting it.")
        if live_projects.working(row["agent"]):
            raise ValueError("The agent is working on this project.")
        folder = Path(row["live"])
        plan = self._deletion_plan(row, request.get("files", False))
        if request.get("expected", plan) != plan:
            raise ValueError("Project files or folders changed. Review them again before deleting.")
        folders = [Path(path) for path in plan["folders"]]
        if plan["whole"]:
            if not _trash(*folders):
                raise OSError("Nothing was deleted. The system trash did not take the folder.")
        else:
            project_files.delete(folder, row["session"], _trash, folders, plan)
        if row["current"]:
            self.session.show(self.session.base.resolve() / "output/live" if plan["whole"] else folder, None)
        return self.page()


class LibraryRequests:
    """List and preview what the edit on screen can use.

    Attributes:
        assets: Effects, overlays and sounds of the workspace.
        clips: Recent moving previews; each holds two short RGB clips.
    """

    def __init__(self, session: "ReviewSession") -> None:
        self.session = session
        self.assets = library_data.Library(session.base)
        self.meaning = library_data.Meaning(session.base)
        self.clips: OrderedDict = OrderedDict()

    def page(self, request: dict) -> dict:
        """List one Library tab. A `meaning` request also puts the closest matches by meaning first."""
        category, query = request["category"], request.get("query") or ""
        group = request.get("group", "")
        if category == "media":
            return dict(self._media(query), category=category)
        for source in library_data.BROWSE[category] if request.get("refresh") else ():
            self.assets.listing(source, refresh=True)
        closest: list[str] = []
        note = ""
        if request.get("meaning") and query and group != library_data.AUDIO_EFFECT_GROUP:
            try:
                closest = self.meaning.search(category, query)
                note = "" if closest or category != "audio" else "Search by meaning starts after the agent's first sound search."
            except Exception as error:  # The words still found something.
                note = f"Found by name only: {str(error)[:160] or type(error).__name__}"
        page = self.assets.page(category, query, offset=int(request.get("offset", 0)), group=group, closest=closest)
        return dict(page, category=category, note=note)

    def item(self, request: dict) -> dict:
        """Prepare the details of one listed item and what plays it."""
        if request["category"] == "footage":
            return self._footage_item(request["item"])
        return library_previews.preview(self.assets, request["category"], request["key"], self.session.tmp / "library")

    def _media(self, query: str) -> dict:
        """List the shots and songs the edit on screen works with."""
        rows = footage(self.session.base, self.session.folder, self.session.viewed)
        words = query.casefold().split()
        shown = [row for row in rows if all(word in f"{row['title']} {row['meta']}".casefold() for word in words)]
        empty = ("" if shown else f"Nothing matches '{query}'." if words else "No videos known for this edit yet.")
        return dict(items=shown, total=len(shown), groups=[], empty=empty, offset=0, limit=max(1, len(shown)))

    def _footage_item(self, item: dict) -> dict:
        """Prepare one listed shot or song for playing."""
        path = Path(item["path"])
        if item["kind"] == "music":
            picture = library_previews.waveform(path, self.session.tmp / "library")
            return dict(item, image=str(picture), play="audio", media=str(path))
        return dict(item, image=item.get("thumb"), play="video", media=str(path))

    def shot_image(self, request: dict) -> str:
        """Return a picture of one listed video."""
        return str(thumbnail(Path(request["path"]), self.session.tmp / "thumbs", width=320))

    def card_image(self, item: dict) -> Optional[str]:
        """Return a small picture of one listed overlay, or None."""
        try:
            path = Path(item["path"])
            if item["kind"] == "image":
                return str(path)
            if path.suffix.lower() in VIDEO_SUFFIXES and path.is_file():
                return str(thumbnail(path, self.session.tmp / "thumbs", width=128))
        except Exception:
            pass
        return None

    def motion(self, category: str, key: str, *, cancelled: Optional[Callable[[], bool]] = None) -> dict:
        """Play an effect or overlay on the built-in clip: plain and treated frames, kept for the last few."""
        if "sample" not in self.clips:
            self.clips["sample"] = library_previews.sample_source()
        frames, fps = self.clips["sample"]
        item = self.assets.find(category, key)
        cache_key: tuple = (category, key)
        if category == "overlays":
            info = Path(item["path"]).stat()
            cache_key += (item["path"], info.st_mtime_ns, info.st_size)
        if cache_key not in self.clips:
            if category == "overlays":
                made = library_previews.overlay_motion(Path(item["path"]), frames)
            else:
                made = library_previews.motion(key, frames, cancelled)
            self.clips[cache_key] = made
            while len(self.clips) > 5:  # The sample and four effects, about 12 MB each.
                oldest = next(k for k in self.clips if k != "sample")
                self.clips.pop(oldest)
        self.clips.move_to_end(cache_key)
        plain, treated = self.clips[cache_key]
        return dict(key=key, fps=fps, plain=plain, treated=treated)


class SettingsRequests:
    """Read and change settings, keys and models of ClipFlow, and the format of the edit on screen."""

    def __init__(self, session: "ReviewSession") -> None:
        self.session = session

    def page(self, *, defer_checks: bool = False) -> dict:
        """Collect every setting and the state of the agents. `defer_checks` leaves out the slower ones."""
        rows = settings.describe()
        size, rate = self.newest()
        rows += [edit_format.setting(edit_format.chosen(self.session.folder, self.session.viewed), size),
                 edit_format.rate_setting(edit_format.chosen_rate(self.session.folder, self.session.viewed), rate)]
        result = dict(settings=rows, agents=agents.connected(self.session.folder), memory=agent_memory.describe())
        if not defer_checks:
            result.update(self.checks(rows))
        return result

    @staticmethod
    def checks(rows: list[dict]) -> dict:
        """Inspect tools and credentials separately from the editable settings."""
        return dict(features=features.describe(rows), keys=api_keys.describe(), key_store=api_keys.store_name())

    def change(self, request: dict) -> dict:
        """Save one setting, or the size or rate of the next version."""
        if (key := request["key"]) in ("size", "fps"):
            read = edit_format.parse if key == "size" else edit_format.parse_rate
            changed = self.format({key: read(request["value"]) if request.get("value") else None})
            return dict(self.page(), saved=key, format=changed)
        settings.save(request["key"], request.get("value") or "")
        return dict(self.page(), saved=request["key"])

    def api_key(self, request: dict) -> dict:
        """Save a key, or remove it when no value is given."""
        if request.get("value"):
            api_keys.save(request["key"], request["value"])
            return dict(self.page(), saved_key=request["key"])
        api_keys.remove(request["key"])
        return dict(self.page(), removed_key=request["key"])

    def newest(self) -> tuple[Optional[tuple[int, int]], Optional[int]]:
        """Return the size and rounded frame rate of the newest version, or None for both before the first one."""
        versions = session_files(self.session.folder, self.session.viewed) if self.session.folder.is_dir() else {}
        if not versions:
            return None, None
        revision, path = next(reversed(versions.items()))
        clock = self.session.load(revision, path)
        return clock.size, round(clock.fps)

    def wanted(self) -> dict:
        """The picked size and frame rate, each None once the newest version has it."""
        size = edit_format.chosen(self.session.folder, self.session.viewed)
        rate = edit_format.chosen_rate(self.session.folder, self.session.viewed)
        if size or rate:
            current, fps = self.newest()
            size, rate = size if size != current else None, rate if rate != fps else None
        return dict(size=size, fps=rate)

    def format(self, request: dict) -> dict:
        """Keep the picked size or rate with the edit, or drop it for None; the agent's next render reads it."""
        reframe = False
        if "fps" in request:
            edit_format.choose_rate(self.session.folder, request["fps"], self.session.viewed)
        elif request["size"] is None:
            edit_format.clear(self.session.folder, self.session.viewed)
        else:
            now, _ = self.newest()
            size = tuple(request["size"])
            if now is None:
                edit_format.record(self.session.folder, size)
            else:
                reframe = edit_format.choose(self.session.folder, size, now, self.session.viewed)
        seen = live_projects.agent_seen(self.session.folder)
        return dict(wanted=self.wanted(), reframe=reframe, working=live_projects.working(seen))

    def remove_model(self, request: dict) -> dict:
        """Delete a downloaded model, or forget a folder of the user."""
        return dict(removed_model=models.remove_model(request["model"]), model=request["model"], **self.page())
