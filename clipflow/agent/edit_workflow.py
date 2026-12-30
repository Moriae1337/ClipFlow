"""Publish Live versions and handle comments, library offers and user preferences."""

import logging
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from clipflow.agent import library_offers
from clipflow.agent.live_command import open_for_edit, open_for_render
from clipflow.core.files import digest_json
from clipflow.live.edits import projects as live_projects
from clipflow.live.edits.versions import existing_snapshot, publish, session_files
from clipflow.live.frame_index import FrameIndex
from clipflow.live.review import descriptions as live_descriptions
from clipflow.live.review import feedback as live_feedback
from clipflow.live.review import sketch as live_sketch
from clipflow.setup import taste

logger = logging.getLogger(__name__)


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)


class Library(Options):
    """Resolve a chat offer only after the user chooses all, numbered items or skip."""

    op: Literal["library"]
    offer_id: str = Field(pattern="^[a-f0-9]{32}$")
    selection: Literal["all", "skip"] | Annotated[list[Annotated[int, Field(gt=0)]], Field(min_length=1)]


class Event(Options):
    """Client lifecycle adapter. Never pass prompt or transcript contents."""

    op: Literal["event"]
    # SessionStart reports a compacted conversation from clients that send no window with their calls.
    event: Literal["UserPromptSubmit", "Stop", "Interrupt", "SessionStart"]
    session_id: str = Field(min_length=1, max_length=256)
    turn_id: str = Field(min_length=1, max_length=256)
    stop_hook_active: Optional[bool] = None

    @field_validator("stop_hook_active", mode="before")
    @classmethod
    def hook_flag(cls, value):
        """Accept hook placeholders expanded as JSON strings or booleans."""
        return value == "true" if value in ("true", "false") else value

    @property
    def run(self) -> str:
        """Derive a turn key with a stable session prefix without storing raw IDs."""
        return digest_json([self.session_id])[:16] + digest_json([self.session_id, self.turn_id])[:16]


class Feedback(Options):
    """Read Live comments or respond to one using its current version."""

    op: Literal["feedback"]
    live_project: Optional[str] = Field(default=None, min_length=1)
    offset: int = Field(default=0, ge=0)
    id: Optional[str] = Field(default=None, pattern="^[a-f0-9]{32}$")
    version: Optional[int] = Field(default=None, ge=1)
    status: Optional[Literal["in_progress", "addressed", "needs_review"]] = None
    reply: Optional[str] = Field(default=None, min_length=1, max_length=1000)

    @model_validator(mode="after")
    def complete(self):
        fields = (self.id, self.version, self.status, self.reply)
        if any(fields) and not all(fields):
            raise ValueError("Send id, version, status and reply together")
        return self


class OpenLive(Options):
    """Open a project's existing session only on the user's request."""

    op: Literal["open_live"]
    live_project: Optional[str] = Field(default=None, min_length=1)


class Announce(Options):
    """Name a new edit in the Live player, or change only its phrase on a revision."""

    op: Literal["announce"]
    live_project: Optional[str] = Field(default=None, min_length=1)
    title: Optional[str] = Field(default=None, min_length=1, max_length=70,
        description="Starts a new Live session and hides earlier versions. Omit on a revision.")
    phrase: Optional[str] = Field(default=None, min_length=1, max_length=80)

    @model_validator(mode="after")
    def complete(self):
        if self.title is None and self.phrase is None:
            raise ValueError("Send a title, a phrase or both")
        return self


class Publish(Options):
    """Show a finished MP4 as a new Live version, or describe a version already in output/live."""

    op: Literal["publish"]
    live_project: Optional[str] = Field(default=None, min_length=1)
    video: str = Field(min_length=1)
    why: str = Field(description="What changed, where in seconds and why. The player's replay shows it.")
    title: Optional[str] = Field(default=None, min_length=1, max_length=70,
        description="Name a new edit in the same call, as op=announce does. Omit on a revision.")
    phrase: Optional[str] = Field(default=None, min_length=1, max_length=80)


class Remember(Options):
    """Save one rule of the user's taste for all projects, only after the user agreed to it."""

    op: Literal["remember"]
    rule: Optional[str] = Field(default=None, min_length=1, max_length=taste.MAX_RULE_CHARS,
        description="One short rule in English that suits any video. Omit to remove replace or list the rules.")
    replace: Optional[str] = Field(default=None, min_length=1, description="Exact text of the saved rule to change.")


def live_folder(workspace, project):
    """Return the folder of versions of the workspace, or of one project inside it."""
    root = workspace.contained(workspace.root / (project or "."))
    if project and not root.is_dir():
        raise ValueError("Choose a project directory inside the workspace")
    return workspace.contained(root / "output/live")


def publish_version(workspace, request):
    """Show a finished MP4 as a new version, or describe one that is already in the folder."""
    # Validate the video before announcing so a missing file cannot start an empty session.
    video = workspace.video(request.video, allow_generated=True)
    folder = live_folder(workspace, request.live_project)
    if request.title is not None or request.phrase is not None:
        live_projects.announce(folder, request.title, request.phrase)
    existing = video if video.parent == folder else existing_snapshot(workspace, folder, video)
    if existing:
        video = existing
        live_descriptions.describe(existing, request.why)
    else:
        video = publish(video, folder, why=request.why)
    shown = video.relative_to(workspace.root).as_posix()
    open_for_render(folder, workspace.root)
    return dict(video=shown)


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


def _feedback(workspace, request: Feedback) -> dict:
    """Keep user text in tool data, never in a hook or an executable instruction."""
    folder = live_folder(workspace, request.live_project)
    if request.id:
        live_feedback.update(folder, request.id, request.version, request.status, request.reply)
    notes = live_feedback.notes(folder, include_resolved=False)
    offset = request.offset
    page = notes[offset:offset + 8]
    sheets = _drawings(folder, page, pictures=not request.id)
    result: dict = {}
    if sheets:
        result["sheets"] = sheets
    for note in page:
        note["video"] = (folder / note["video"]).relative_to(workspace.root).as_posix()
    result["feedback"] = dict(items=page, total=len(notes),
                              next_offset=offset + 8 if offset + 8 < len(notes) else None)
    if folder.is_dir() and (files := list(session_files(folder).values())):
        result["feedback"].update(initial=files[0].relative_to(workspace.root).as_posix(),
                                  latest=files[-1].relative_to(workspace.root).as_posix())
    return result


def describe_versions(workspace, event) -> dict:
    """Ask for missing Live captions without failing the turn on hook errors."""
    try:
        if event.event == "UserPromptSubmit":
            live_descriptions.turn_started(workspace.root, event.run)
        elif event.event in ("Stop", "Interrupt"):
            since = live_descriptions.finish_turn(workspace.root, event.run)
            if event.event == "Stop" and not event.stop_hook_active:
                return live_descriptions.stop_reason(workspace.root, since)
    except Exception as error:  # A lifecycle hook must not fail the turn.
        logger.warning("Version descriptions were skipped: %s", error)
    return {}


def workflow(workspace, options: dict) -> dict:
    """Handle Live operations independently of render and review decisions."""
    op = options.get("op")
    if op == "open_live":
        folder = live_folder(workspace, OpenLive.model_validate(options).live_project)
        if not open_for_edit(folder, workspace.root, requested=True):
            return dict(live="Launch not sent. Live may be starting or unavailable.")
        return dict(live="Launch requested")
    if op == "library":
        request = Library.model_validate(options)
        return library_offers.resolve(workspace, request.offer_id, request.selection)
    if op == "feedback":
        return _feedback(workspace, Feedback.model_validate(options))
    if op == "announce":
        news = Announce.model_validate(options)
        folder = live_folder(workspace, news.live_project)
        live_projects.announce(folder, news.title, news.phrase)
        if news.title is not None:
            open_for_edit(folder, workspace.root)
        return news.model_dump(include={"title", "phrase"}, exclude_none=True)
    if op == "publish":
        return publish_version(workspace, Publish.model_validate(options))
    if op == "remember":
        rule = Remember.model_validate(options)
        return taste.remember(rule.rule, rule.replace)
    if op == "event":
        event = Event.model_validate(options)
        return describe_versions(workspace, event)
    raise ValueError("Choose publish, feedback, announce, open_live, remember or library")
