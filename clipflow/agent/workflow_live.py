"""Connect the edit workflow to the Live player: versions, the user's comments and drawings."""

import logging

from clipflow.editing.review import review_memory as memory
from clipflow.live import descriptions as live_descriptions
from clipflow.live import feedback as live_feedback
from clipflow.live import sketch as live_sketch
from clipflow.live.player_service import FrameIndex
from clipflow.live.versions import existing_snapshot, publish, session_files

logger = logging.getLogger(__name__)


def live_folder(workspace, project):
    """Return the folder of versions of the workspace, or of one project inside it."""
    root = workspace.contained(workspace.root / (project or "."))
    if project and not root.is_dir():
        raise ValueError("Choose a project directory inside the workspace")
    return workspace.contained(root / "output/live")


def publish_version(workspace, request):
    """Show a finished MP4 as a new version, or describe one that is already in the folder."""
    video = memory.rendered_video(workspace, request.video)
    folder = live_folder(workspace, request.live_project)
    existing = video if video.parent == folder else existing_snapshot(workspace, folder, video)
    if existing:
        video = existing
        live_descriptions.describe(existing, request.why)
    else:
        video = publish(video, folder, why=request.why)
    return dict(video=video.relative_to(workspace.root).as_posix())


def _drawings(folder, page, pictures: bool) -> list[bytes]:
    """Replace stored drawings with their positions and return the pictures of the open ones."""
    sheets, clocks = [], {}
    for note in page:
        sketch = note.get("sketch")
        if not sketch:
            continue
        note["sketch"] = live_sketch.summary(sketch)
        if not pictures or note["status"] == "addressed":
            continue
        try:
            if note["video"] not in clocks:
                clocks[note["video"]] = FrameIndex(folder / note["video"])
            sheets.append(live_sketch.sheet(clocks[note["video"]].pixels(sketch["frame"]), sketch["marks"]))
            note["sketch"]["sheet"] = len(sheets)
        except Exception as exc:  # The comment and positions still reach the agent without the picture.
            note["sketch"]["error"] = f"Drawing picture unavailable: {exc}"
    return sheets


def attach_feedback(workspace, result, request=None):
    """Keep user text in tool data, never in a hook or an executable instruction."""
    project = request.live_project if request else result.get("direction", {}).get("live_project")
    folder = live_folder(workspace, project)
    if request and request.id:
        live_feedback.update(folder, request.id, request.version, request.status, request.reply)
    if not request and not (folder / live_feedback.DB).is_file():
        return result
    info = None
    if result.get("baseline"):
        path = memory.rendered_video(workspace, result["baseline"])
        info = live_feedback.navigation(path)
        if path.parent == folder:
            info = live_feedback.read_navigation(path)
    notes = live_feedback.notes(folder, include_resolved=False, info=info)
    offset = request.offset if request else 0
    if notes or request:
        page = notes[offset:offset + 8]
        sheets = _drawings(folder, page, pictures=bool(request and not request.id))
        if sheets:
            result["sheets"] = sheets
        for note in page:
            note["video"] = (folder / note["video"]).relative_to(workspace.root).as_posix()
        result["feedback"] = dict(items=page, total=len(notes),
                                  next_offset=offset + 8 if offset + 8 < len(notes) else None)
        if request and folder.is_dir():
            files = list(session_files(folder).values())
            if files:
                result["feedback"].update(initial=files[0].relative_to(workspace.root).as_posix(),
                                          latest=files[-1].relative_to(workspace.root).as_posix())
    return result


def describe_versions(workspace, event, result: dict) -> dict:
    """Track turns and, when nothing else continues the agent, ask for missing version descriptions.

    Hook failures must never stop the agent, so this only ever adds a reason or returns `result`.
    """
    try:
        if event.event == "UserPromptSubmit":
            live_descriptions.turn_started(workspace.root, event.run)
        elif event.event == "Stop" and not result:
            return live_descriptions.stop_reason(workspace.root, event.run)
    except Exception as error:  # A lifecycle hook must not fail the turn.
        logger.warning("Version descriptions were skipped: %s", error)
    return result
