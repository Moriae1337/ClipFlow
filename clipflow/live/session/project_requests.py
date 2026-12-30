"""Answer the Projects panel: list, open, rename and delete edits."""

import threading
from pathlib import Path
from typing import Any

from clipflow.live.edits import project_files
from clipflow.live.edits import projects as live_projects
from clipflow.live.edits.versions import session_files
from clipflow.live.library.library_previews import thumbnail
from clipflow.live.requirements import requirements
from clipflow.live.review import descriptions as live_descriptions
from clipflow.live.review import feedback as live_feedback


def _trash(path: Path) -> bool:
    """Move a folder to the Recycle Bin or its equivalent and tell whether it went."""
    from PySide6.QtCore import QFile

    return QFile(str(path)).moveToTrash()


class ProjectRequests:
    """Work with the edits of the workspace. Requests can name only an edit that was listed."""

    def __init__(self, session):
        self.session = session
        self.listing = threading.Lock()
        self.listed: dict = {}  # The projects last shown, by folder and session.

    def page(self):
        session = self.session
        folder, viewed = session.folder, session.viewed
        with self.listing:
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
                    rows.insert(0, dict(name=name or session.title(), live=current, root=str(folder.parent.parent),
                                        place=current, kind="live", session=None, active=True, current=True,
                                        modified=0, size=0, versions=versions, to_check=0, waiting=0, agent=None, latest=None))
            self.listed = {(row["live"], row["session"]): row for row in rows}
            return dict(projects=rows, requirements=requirements(probe_only=True))

    def details(self, request) -> dict:
        """Tell where one listed edit stands: its last version and the answered notes, newest first."""
        row = self.listed[request["path"], request.get("session")]
        result: dict[str, Any] = dict(video=None, version=None, why=None, notes=[])
        if row["latest"]:
            try:
                from clipflow.picture.rendering.stream_info import probe_stream

                stream = probe_stream(Path(row["latest"]))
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

    def preview(self, request):
        """Read one frame only for a listed project whose latest version still matches."""
        row = self.listed.get((request["path"], request.get("session")))
        if row and row["latest"] and row["latest"] == request["latest"]:
            return str(thumbnail(Path(row["latest"]), self.session.tmp / "thumbs", width=448))
        return None

    def _listed(self, request):
        """Find a listed project, so a request can never name another folder."""
        rows = [r for r in self.page()["projects"] if r["live"] == request["path"]]
        key = request.get("session")
        row = next((r for r in rows if (r["session"] == key if key else r["active"])), None)
        if not row:
            raise ValueError("This project is no longer available.")
        return row

    def switch(self, request):
        """Open a listed edit. Resume redirects new renders only when the agent is idle."""
        row = self._listed(request)
        folder = Path(row["live"])
        session = None if row["active"] else row["session"]
        if request["action"] == "switch":
            if row["kind"] == "previews":
                live_projects.seed(Path(row["root"]))
        elif session:
            if live_projects.working(live_projects.agent_seen(folder)):
                return dict(self.session.show(folder, session), name=row["name"], destination=False)
            live_projects.restore(folder, session)
            return dict(self.session.show(folder, None), name=row["name"], destination=True)
        return dict(self.session.show(folder, session), name=row["name"])

    def rename(self, request):
        row = self._listed(request)
        name = " ".join(str(request["name"]).split())[:70]
        if not name:
            raise ValueError("Give the project a name.")
        live_projects.change(Path(row["live"]), row["session"], title=name)
        return self.page()

    def files(self, request):
        """Preview the exact version paths and optionally check for additional folders."""
        return self._deletion_plan(self._listed(request), request.get("files", False))

    def _deletion_plan(self, row: dict, files: bool) -> dict:
        folder = Path(row["live"])
        _, videos, metadata = project_files.deletion_files(folder, row["session"])
        found = project_files.working_files(folder, row["session"], self.session.base, list(self.listed.values())) if files else None
        return dict(current=row["current"], videos=list(map(str, videos.values())), metadata=list(map(str, metadata)),
                    size=sum(path.stat().st_size for path in [*videos.values(), *metadata]),
                    folders=sorted(map(str, found["paths"])) if found else [],
                    extra=found["size"] if found else 0, whole=found["whole"] if found else None)

    def delete(self, request):
        """Delete an idle edit and detach the player if its reviewed session was removed."""
        row = self._listed(request)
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
