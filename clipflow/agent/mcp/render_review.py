"""Bind completed video renders to the originating MCP connection and client turn."""

import time
from weakref import WeakKeyDictionary

from clipflow.agent import edit_workflow, library_offers, live_command
from clipflow.live.edits.versions import current_session


def rendered_video(route, report):
    """Only accept delivery fields produced by full render operations."""
    if report.get("error") or report.get("partial") is True or report.get("status") in (
        "failed", "cancelled", "partial", "error", "blocked", "rejected",
    ):
        return None
    if route in ("edit_visuals.render", "edit_visuals.enhance"):
        return report.get("output")
    return None


class RenderReview:
    """Keep hook bindings local to each connection. Never guess between overlapping turns."""

    def __init__(self, server):
        self.server = server
        self.connections = WeakKeyDictionary()
        self.started = time.time_ns()
        self.edit_start = WeakKeyDictionary()
        self.live_offers = WeakKeyDictionary()

    def connection(self):
        """Return the transport session of the current call."""
        try:
            return self.server.get_context().session
        except ValueError:
            # In-process FastMCP calls have no transport session.
            return self.server

    def _live_offer(self, workspace, folder):
        """Give the agent one optional chat action per edit, including unnamed edits."""
        seen = self.live_offers.setdefault(self.connection(), {})
        session = current_session(folder)
        if seen.get(folder) == session:
            return {}
        seen[folder] = session
        if not live_command.can_offer_live(folder):
            return {}
        project = folder.parent.parent
        if folder != project / "output/live" or not project.is_relative_to(workspace.root):
            return {}
        options = {"op": "open_live"}
        if project != workspace.root:
            options["live_project"] = project.relative_to(workspace.root).as_posix()
        return dict(live_offer=dict(
            instruction="If the user hasn't decided, offer 'Open Live' or 'Keep closed' once in their language. "
                        "Use request_user_input_async or other nonblocking choices if available, otherwise text. "
                        "Continue editing. Call review_edit with this action and options only on user request.",
            action="workflow", options=options))

    def snapshot_offers(self, workspace, snapshot):
        """Offer Live once for an automatically saved render."""
        return self._live_offer(workspace, (workspace.root / snapshot).parent)

    def _offer(self, workspace):
        connection = self.connection()
        boundary = time.time_ns()
        result = library_offers.attach(workspace, self.edit_start.get(connection, self.started))
        if "library_error" not in result:
            self.edit_start[connection] = boundary
        return result

    def workflow(self, workspace, options):
        """Offer components on delivery or remind the client when a standalone task ends."""
        if options.get("op") == "offer":
            if set(options) != {"op"}:
                raise ValueError("Use op=offer without additional options")
            return self._offer(workspace)
        result = edit_workflow.workflow(workspace, options)
        if options.get("op") == "event" and options.get("event") == "Stop" and not result:
            event = edit_workflow.Event.model_validate(options)
            connection = self.connection()
            turns = self.connections.get(connection, set())
            if not event.stop_hook_active and turns == {event.run}:
                since = self.edit_start[connection]
                if library_offers.attach(workspace, since, check_only=True).get("pending"):
                    turns.discard(event.run)
                    return dict(decision="block", reason=library_offers.STOP_REASON)
        if options.get("op") == "announce" and options.get("title"):
            self.edit_start[self.connection()] = time.time_ns()
            folder = edit_workflow.live_folder(workspace, (options.get("live_project") or "").strip())
            result.update(self._live_offer(workspace, folder))
        if options.get("op") == "publish":
            result.update(self._offer(workspace))
            result.update(self._live_offer(workspace, (workspace.root / result["video"]).parent))
        return result

    def event(self, options, result):
        """Track Live session identity without scheduling review passes."""
        event = edit_workflow.Event.model_validate(options)
        if event.event == "SessionStart":
            return
        connection = self.connection()
        turns = self.connections.setdefault(connection, set())
        if event.event == "UserPromptSubmit":
            self.edit_start[connection] = time.time_ns()
            turns.add(event.run)
        elif result.get("decision") != "block":
            turns.discard(event.run)
