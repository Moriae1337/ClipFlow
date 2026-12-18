"""Bind completed video renders to the originating MCP connection and Codex turn."""

import json
import sqlite3
from dataclasses import dataclass
from typing import Literal
from weakref import WeakKeyDictionary

from clipflow.application.mcp import edit_workflow

TaskScope = Literal["full_edit", "targeted"]
_AMBIGUOUS = object()


@dataclass
class _Turn:
    run: str
    scope: TaskScope | None = None


def rendered_video(route, report):
    """Only accept delivery fields produced by full render operations."""
    if route == "preview_edit":
        return report.get("preview") if report.get("state") == "done" else None
    if route == "export_edit.project":
        if report.get("start") != 0 or report.get("end") != report.get("total"):
            return None
        return report.get("output")
    if route in ("export_edit.timeline", "compose_layers.render"):
        return report.get("video")
    if route in ("explore_motion.render", "mix_audio.render", "design_sound.overlay",
                 "compose_layers.stack", "compose_layers.encode"):
        return report.get("output")
    return None


class RenderReview:
    """Keep hook bindings local to each connection. Never guess between overlapping turns."""

    def __init__(self, server):
        self.server = server
        self.connections = WeakKeyDictionary()

    def _turns(self):
        try:
            connection = self.server.get_context().session
        except ValueError:
            # In-process FastMCP calls have no transport session.
            connection = self.server
        return self.connections.setdefault(connection, {})

    def event(self, options, result):
        event = edit_workflow.Event.model_validate(options)
        turns = self._turns()
        if event.event == "UserPromptSubmit":
            turns.setdefault(event.run, _Turn(event.run))
        elif result.get("decision") != "block":
            turns.pop(event.run, None)

    def capture(self):
        """Capture identity before rendering, including across a long await."""
        turns = self._turns()
        if len(turns) > 1:
            return _AMBIGUOUS
        return next(iter(turns.values()), None)

    async def frames(self, jobs, actions, options):
        """Credit only image-bearing responses from the current turn's render."""
        import anyio

        turn = self.capture()
        args = dict(options)
        run = args.pop("run", None)
        if isinstance(turn, _Turn):
            if run is not None and run != turn.run:
                raise ValueError("Use the current turn key for frame review")
            run = turn.run
        elif run is not None:
            run = edit_workflow.Control(op="status", run=run).run
            if turn is _AMBIGUOUS and run not in self._turns():
                raise ValueError("Unknown turn key for this connection")
        if not run or not isinstance(args.get("video"), str):
            return await actions.call("review_edit", "frames", args)
        path = jobs.workspace.video(args["video"], allow_generated=True)
        signature = edit_workflow.frame_signature(path)
        result = await actions.call("review_edit", "frames", args)
        if any(part.type == "image" and part.data for part in result):
            indices = json.loads(result[0].text)["frame_indices"]
            await anyio.to_thread.run_sync(
                edit_workflow.record_frames, jobs.workspace, run, path, signature, indices
            )
        return result

    async def attach(self, jobs, turn, scope, route, result):
        """Attach review status only after the host returns a completed video."""
        import anyio

        if turn is None:
            return result
        report = result if isinstance(result, dict) else json.loads(result[0].text)
        if route == "preview_edit" and report.get("state") == "rendering":
            if turn is not _AMBIGUOUS and turn.scope is None and scope:
                turn.scope = scope
            return result
        video = rendered_video(route, report)
        if not video:
            return result
        if turn is _AMBIGUOUS:
            return dict(report, review_workflow=dict(
                status="unbound", next="Multiple turns on this connection. Start review_edit.workflow "
                "explicitly with your turn key and rendered file."))
        if self._turns().get(turn.run) is not turn:
            return result
        if turn.scope is None:
            turn.scope = scope or "full_edit"
        if turn.scope == "targeted":
            return result
        try:
            review = await anyio.to_thread.run_sync(
                edit_workflow.register_render, jobs.workspace, turn.run, video
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            # A journal failure must not lose the path of a successful render.
            review = dict(run=turn.run, status="unbound", error=str(exc),
                          next="Check review_edit.workflow status before delivery. Report missing review.")
        return dict(report, review_workflow=review)
