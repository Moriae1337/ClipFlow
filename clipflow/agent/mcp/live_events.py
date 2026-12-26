"""Observe MCP activity and report the Live version saved for a finished video."""

import json
import logging
import os
import time
import uuid

import anyio

from clipflow.agent.live_command import open_for_render
from clipflow.agent.mcp.advice import publication
from clipflow.agent.mcp.render_review import rendered_video
from clipflow.agent.mcp.routes import ACTIONS
from clipflow.core.files import write_json_atomic
from clipflow.core.processes import record_operation
from clipflow.live import activity as live_activity
from clipflow.live import journal
from clipflow.live.versions import existing_snapshot, staged_snapshot

logger = logging.getLogger(__name__)

_DEFAULT = {
    "inspect_scene": "view",
    "inspect_music": "structure",
    "prepare_audio": "compare",
    "design_sound": "search",
    "mix_audio": "render",
    "explore_motion": "inspect",
    "review_edit": "cut",
    "export_edit": "project",
}
_CUSTOM = {
    "inspect_media": {"frames", "listen", "sync", "measure"},
    "inspect_catalog": {"shots", "lines", "song"},
    "mix_audio": {"place"},
    "review_edit": {"compare", "workflow", "record", "memory", "sync", "timeline"},
    "inspect_scene": {"prepare"},
    "export_edit": {"changes", "deliver"},
    "explore_motion": {"compare"},
}


def route_for(name, arguments):
    """Use only public operation names, including the implicit defaults."""
    if name == "project_context":
        return "project_context"
    action = arguments.get("action") or _DEFAULT.get(name)
    if isinstance(action, str) and (
        action == _DEFAULT.get(name) or action in ACTIONS.get(name, {}) or action in _CUSTOM.get(name, ())
    ):
        return f"{name}.{action}"
    if name in ACTIONS or name in {"preview_edit", "check_cut", "plan_cut"}:
        return name
    return "unknown"


def _response_sizes(result):
    """Measure text and encoded media lengths without logging their contents."""
    parts = result[0] if isinstance(result, tuple) else result
    if not isinstance(parts, list):
        return {}
    text = media = 0
    for part in parts:
        if getattr(part, "type", None) == "text":
            text += len(part.text.encode("utf-8"))
        elif getattr(part, "type", None) in {"audio", "image"}:
            media += len(part.data)
        elif getattr(part, "type", None) == "resource":
            media += len(getattr(part.resource, "blob", "") or "")
    return dict(text_bytes=text, media_base64_bytes=media, parts=len(parts))


def _payload(result):
    if isinstance(result, tuple):
        return result[1] if isinstance(result[1], dict) else {}
    if isinstance(result, dict):
        return result
    if result and getattr(result[0], "type", None) == "text":
        try:
            value = json.loads(result[0].text)
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    return {}


def _recent(path):
    if path.is_file() and not path.is_symlink():
        try:
            events = json.loads(path.read_text(encoding="utf8"))
            if isinstance(events, list):
                return [row for row in events[-63:] if isinstance(row, dict)]
        except ValueError:
            pass
    return []


def _current(folder, started):
    session = folder / ".session.json"
    if not session.is_file() or session.is_symlink():
        return True
    return json.loads(session.read_text(encoding="utf8")).get("started", 0) <= started


class Observation:
    """One actual tool invocation, correlated independently of overlapping calls."""

    def __init__(self, workspace, name, arguments):
        self.workspace = workspace
        self.route = route_for(name, arguments)
        self.options = arguments.get("options") or arguments
        self.call = uuid.uuid4().hex
        self.started = time.time()
        self.clock = time.monotonic()
        self.fields = {**arguments, **self.options} if isinstance(self.options, dict) else arguments
        self.journal = None  # The Live folder that keeps this call, once it started.

    def completed(self, result):
        """Deliver the terminal job event even if the client never polls again."""
        self.send("done", result, background=True)

    def send(self, phase, result=None, background=False, error=""):
        """Show the call in an open player and keep it in the project's journal."""
        receipt = {}
        version = self._show(phase, result, background, receipt)
        try:
            if phase == "started":
                folder = journal.project_folder(self.workspace.root, self.fields)
                if folder.is_dir() and folder.resolve() == folder:
                    journal.begin(folder, self.call, self.route, self.fields, self.started)
                    self.journal = folder
            elif self.journal:
                report = _payload(result)
                journal.finish(self.journal, self.call, _phase(report, result) if phase == "done" else phase,
                               round((time.monotonic() - self.clock) * 1000), error or str(report.get("error") or ""),
                               version, journal.results(self.route, report) if phase == "done" else None)
        except Exception as error:  # The journal is optional: editing goes on without it.
            logger.warning("The player's journal missed a call: %s", error)

        return receipt

    def _show(self, phase, result, background, receipt):
        """Isolate every viewer failure from MCP, including an unavailable workspace.

        Returns:
            The published version this call made or looked at, or None.
        """
        try:
            if phase != "started" and os.environ.get("CLIPFLOW_PROFILE"):
                status = _phase(_payload(result), result) if phase == "done" else phase
                record_operation(self.route, time.monotonic() - self.clock, call=self.call,
                                 status=status, background=background, **_response_sizes(result))
            folder = self.journal or self.workspace.root / "output/live"
            publish = phase == "done" and self._full_video(result)
            if publish:
                receipt["snapshot"] = None
                if folder.resolve() != folder or not _current(folder, self.started):
                    return None
                folder.mkdir(parents=True, exist_ok=True)
            version = self._record(folder, phase, result, background, receipt)
            if publish and version:
                open_for_render(folder, self.workspace.root)
            return version
        except Exception as error:  # Never turn a viewer failure into a render failure.
            logger.warning("The player missed a call: %s", error)
            return None

    def _full_video(self, result):
        """Keep full MP4s even while the viewer is starting, closed or disabled."""
        report = _payload(result)
        if _phase(report, result) != "done":
            return False
        if self.fields.get("preview") is not None or self.fields.get("transparent") or self.fields.get("dry_run"):
            return False
        video = rendered_video(self.route, report)
        # _media validates the path. A missing file must also produce a publication error.
        return isinstance(video, str) and video.lower().endswith(".mp4")

    def _record(self, folder, phase, result, background, receipt):
        """Publish a finished edit or append activity for a watching player."""
        if not folder.is_dir() or folder.resolve() != folder:
            return None
        event = dict(call=self.call, route=self.route, started=self.started, background=background)
        publish = "snapshot" in receipt
        with live_activity.writer(folder, publish=publish) as enabled:
            if not enabled or not _current(folder, self.started):
                return None
            video = None
            if phase == "done":
                report = _payload(result)
                phase = _phase(report, result)
                if phase == "done":
                    video = self._media(folder, event, result, report, receipt)
            if not video:
                self._append(folder, phase, event)
                return event.get("render") or event.get("marker")

        # A long copy must not starve concurrent MCP calls of the writer lock.
        try:
            with staged_snapshot(video, folder) as commit:
                with live_activity.writer(folder, publish=publish) as enabled:
                    if enabled and _current(folder, self.started):
                        snapshot = existing_snapshot(self.workspace, folder, video) or commit()
                        if publish:
                            receipt["snapshot"] = snapshot.relative_to(self.workspace.root).as_posix()
                        event["render"] = live_activity.revision_key(snapshot)
                        self._append(folder, phase, event)
        except (OSError, ValueError):
            with live_activity.writer(folder, publish=publish) as enabled:
                if enabled and _current(folder, self.started):
                    event["preview_failed"] = True
                    self._append(folder, phase, event)
        return event.get("render")

    def _append(self, folder, phase, event):
        path = folder / ".activity.json"
        recent = _recent(path)
        if phase in ("preparing", "rendering") and any(
            row.get("call") == self.call and row.get("background") for row in recent
        ):
            return
        event.update(phase=phase, updated=time.time(), ms=round((time.monotonic() - self.clock) * 1000))
        write_json_atomic(path, [*recent, event])

    def _media(self, folder, event, result, report, receipt):
        video = rendered_video(self.route, report)
        if self.route in {"compose_layers.preview", "compose_layers.render", "export_edit.timeline"}:
            video = video or report.get("preview")
        if video:
            try:
                path = self.workspace.video(video, allow_generated=True)
                if path.suffix.lower() == ".mp4":
                    existing = existing_snapshot(self.workspace, folder, path)
                    if not existing:
                        return path
                    if "snapshot" in receipt:
                        receipt["snapshot"] = existing.relative_to(self.workspace.root).as_posix()
                    event["render"] = live_activity.revision_key(existing)
            except (OSError, ValueError, TypeError, KeyError):
                event["preview_failed"] = True
        elif not event["background"]:
            key = live_activity.report(
                self.workspace,
                self.route,
                self.options,
                report if self.route in {"review_edit.compare", "review_edit.cut"} else result,
            )
            if key:
                event["marker"] = key
        return None


def _phase(report, result):
    state = report.get("state") or report.get("status")
    if state in (
        "preparing",
        "rendering",
        "queued",
        "running",
        "failed",
        "cancelled",
        "open",
        "blocked",
        "partial",
        "error",
        "paused",
        "rejected",
        "pending",
    ):
        return state
    if report.get("error") or getattr(result, "isError", False):
        return "failed"
    if report.get("partial") is True:
        return "partial"
    return "done"


async def observe(workspace, invoke, name, arguments, *, reviews=None):
    """Capture dispatch, including SDK validation failures and cancellation."""
    if workspace is None or not isinstance(arguments, dict):
        return await invoke(name, arguments)
    event = Observation(workspace, name, arguments)
    await anyio.to_thread.run_sync(event.send, "started")
    token = live_activity.worker_completed.set(event.completed)
    try:
        result = await invoke(name, arguments)
    except BaseException as exc:
        phase = "cancelled" if isinstance(exc, anyio.get_cancelled_exc_class()) else "failed"
        with anyio.CancelScope(shield=True):
            await anyio.to_thread.run_sync(event.send, phase, None, False, str(exc) if phase == "failed" else "")
        raise
    finally:
        live_activity.worker_completed.reset(token)
    receipt = await anyio.to_thread.run_sync(event.send, "done", result)
    if receipt.get("snapshot") and reviews and "review_workflow" not in _payload(result):
        receipt.update(await anyio.to_thread.run_sync(reviews.targeted_offer, workspace, arguments.get("task_scope")))
    return publication(result, **receipt) if receipt else result
