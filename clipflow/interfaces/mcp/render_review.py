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


def _video(route, report):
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
        video = _video(route, report)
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
