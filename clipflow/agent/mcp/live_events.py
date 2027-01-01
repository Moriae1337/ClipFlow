"""Keep every MCP call in the Live journal and publish the videos they finish."""

import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import anyio

from clipflow.agent.live_launch import open_for_render
from clipflow.agent.mcp.advice import publication
from clipflow.agent.mcp.replies import Reply
from clipflow.agent.mcp.routes import ACTIONS
from clipflow.agent.project import LiveFormatMismatch, require_live_format
from clipflow.core.processes import record_operation
from clipflow.core.workspace import Workspace
from clipflow.live import presence
from clipflow.live.edits.versions import existing_snapshot, revision_key, staged_snapshot, target
from clipflow.live.review import journal

if TYPE_CHECKING:
    from clipflow.agent.mcp.workflow import Offers

logger = logging.getLogger(__name__)

_DEFAULT = {"prepare_audio": "separate", "review_edit": "workflow"}
_VIDEOS = ("edit_visuals.prepare_video", "edit_visuals.enhance")  # Routes that produce an MP4 for Live.


def route_for(name: str, arguments: dict[str, Any]) -> str:
    """Use only public operation names, including the implicit defaults."""
    action = arguments.get("action") or _DEFAULT.get(name)
    if isinstance(action, str) and (action == _DEFAULT.get(name) or action in ACTIONS.get(name, {})):
        return f"{name}.{action}"
    if name in ACTIONS or name in _DEFAULT:
        return name
    return "unknown"


def _response_sizes(parts: Reply) -> dict[str, int]:
    """Measure text and encoded picture lengths without logging their contents."""
    text = sum(len(part.text.encode("utf-8")) for part in parts if part.type == "text")
    media = sum(len(part.data) for part in parts if part.type == "image")
    return dict(text_bytes=text, media_base64_bytes=media, parts=len(parts))


def reply_fields(parts: Reply) -> dict[str, Any]:
    """Read the JSON report of a reply, or an empty one."""
    if parts and parts[0].type == "text":
        try:
            value = json.loads(parts[0].text)
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    return {}


def _current(folder: Path, started: float) -> bool:
    """Tell whether the edit that was open when a call started is still the one the agent works in."""
    session = folder / ".session.json"
    if not session.is_file() or session.is_symlink():
        return True
    return json.loads(session.read_text(encoding="utf8")).get("started", 0) <= started


class Observation:
    """One actual tool invocation, correlated independently of overlapping calls."""

    def __init__(self, workspace: Workspace, name: str, arguments: dict[str, Any]) -> None:
        self.workspace = workspace
        self.route = route_for(name, arguments)
        self.options = arguments.get("options") or arguments
        self.call = uuid.uuid4().hex
        self.started = time.time()
        self.clock = time.monotonic()
        self.fields = {**arguments, **self.options} if isinstance(self.options, dict) else arguments
        self.journal: Optional[Path] = None  # The Live folder that keeps this call, once it started.

    def send(self, phase: str, result: Optional[Reply] = None, error: str = "") -> dict[str, Any]:
        """Keep the call in the project's journal and publish the video it made.

        Returns:
            For a call that made a video, its `snapshot` path or None, and `live_error` when Live refused it.
        """
        receipt: dict[str, Any] = {}
        try:
            report = reply_fields(result or [])
            status = _phase(report) if phase == "done" else phase
            if phase == "started":
                folder = journal.project_folder(self.workspace.root, self.fields)
                if folder.is_dir() and folder.resolve() == folder:
                    journal.begin(folder, self.call, self.route, self.fields, self.started)
                    self.journal = folder
                return receipt
            if os.environ.get("CLIPFLOW_PROFILE"):
                record_operation(self.route, time.monotonic() - self.clock, call=self.call,
                                 status=status, **_response_sizes(result or []))
            version = self._version(report, receipt) if phase == "done" else None
            if self.journal:
                journal.finish(self.journal, self.call, status,
                               round((time.monotonic() - self.clock) * 1000), error or str(report.get("error") or ""),
                               version, journal.results(self.route, report) if phase == "done" else None)
        except Exception as error:  # The journal is optional: editing goes on without it.
            logger.warning("The player's journal missed a call: %s", error)
        return receipt

    def _version(self, report: dict[str, Any], receipt: dict[str, Any]) -> Optional[str]:
        """Return the key of the version this call made or worked on, or None. A viewer failure is only logged."""
        folder = self.journal or self.workspace.root / "output/live"
        video = report.get("output") if self.route in _VIDEOS else None
        try:
            if not isinstance(video, str) or not video.lower().endswith(".mp4"):
                source = self.fields.get("video") or self.fields.get("path")
                match = target(self.workspace, folder, source) if isinstance(source, str) else None
                return match[1] if match else None
            receipt["snapshot"] = None
            snapshot = self._publish(folder, video)
            if snapshot is None:
                return None
            receipt["snapshot"] = snapshot.relative_to(self.workspace.root).as_posix()
            open_for_render(folder, self.workspace.root)
            return revision_key(snapshot)
        except LiveFormatMismatch as error:
            receipt["live_error"] = str(error)
        except Exception as error:
            if receipt:
                logger.warning("The player missed a video: %s", error)
        return None

    def _publish(self, folder: Path, video: str) -> Optional[Path]:
        """Snapshot a finished video, or return None when another edit has started since the call began."""
        if folder.resolve() != folder or not _current(folder, self.started):
            return None
        folder.mkdir(parents=True, exist_ok=True)
        path = self.workspace.video(video, allow_generated=True)
        if existing := existing_snapshot(self.workspace, folder, path):
            return existing
        require_live_format(folder, path)
        # A long copy must not starve concurrent calls of the writer lock.
        with staged_snapshot(path, folder) as commit, presence.writer(folder) as acquired:
            if not acquired or not _current(folder, self.started):
                return None
            return existing_snapshot(self.workspace, folder, path) or commit()


def _phase(report: dict[str, Any]) -> str:
    """Name how a completed call ended. A reply can still report a failure or an unfinished index."""
    state = report.get("state") or report.get("status")
    if report.get("error") or state in ("failed", "error"):
        return "failed"
    return "partial" if report.get("partial") is True else "done"


async def observe(workspace: Workspace, invoke: Callable[[str, dict[str, Any]], Awaitable[Reply]],
                  name: str, arguments: dict[str, Any], *, offers: Optional["Offers"] = None) -> Reply:
    """Capture dispatch, including MCP validation failures and cancellation."""
    event = Observation(workspace, name, arguments)
    await anyio.to_thread.run_sync(event.send, "started")
    try:
        result = await invoke(name, arguments)
    except BaseException as exc:
        phase = "cancelled" if isinstance(exc, anyio.get_cancelled_exc_class()) else "failed"
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(event.send, phase, None, str(exc) if phase == "failed" else "")
        raise
    receipt = await anyio.to_thread.run_sync(event.send, "done", result)
    if receipt.get("snapshot") and offers:
        folder = (workspace.root / receipt["snapshot"]).parent
        receipt.update(await anyio.to_thread.run_sync(offers.live, workspace, folder))
    return publication(result, **receipt) if receipt else result
