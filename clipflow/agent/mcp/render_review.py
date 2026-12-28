"""Bind completed video renders to the originating MCP connection and client turn."""

import base64
import io
import json
import sqlite3
import time
import wave
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4
from weakref import WeakKeyDictionary, WeakSet

from clipflow.agent import edit_workflow, library_offers
from clipflow.agent.mcp.hearing import UNHEARD, hears, measure_sound, sync_context

TaskScope = Literal["full_edit", "targeted"]
_AMBIGUOUS = object()
# Renders that can be a complete draft. Other routes finish or test an edit.
_DRAFT_ROUTES = ("preview_edit", "export_edit.project", "export_edit.timeline")


@dataclass
class _Turn:
    run: str
    scope: TaskScope | None = None
    manual: bool = False  # started by the agent on a connection without hooks


def rendered_video(route, report):
    """Only accept delivery fields produced by full render operations."""
    if report.get("error") or report.get("partial") is True or report.get("status") in (
        "failed", "cancelled", "partial", "error", "blocked", "rejected",
    ):
        return None
    if route == "preview_edit":
        return report.get("preview") if report.get("state") == "done" else None
    if route == "export_edit.changes":
        return next((item.get("output") for item in report.get("previews", [])
                     if item.get("start") == 0 and item.get("end") == report.get("total")), None)
    if route == "export_edit.project":
        if report.get("start") != 0 or report.get("end") != report.get("total"):
            return None
        return report.get("output")
    if route in ("export_edit.timeline", "compose_layers.render"):
        return report.get("video")
    if route in ("explore_motion.render", "mix_audio.render", "design_sound.overlay",
                 "compose_layers.stack", "compose_layers.encode", "export_edit.enhance"):
        return report.get("output")
    return None


def rendered_files(route, report):
    """List the finished files of an export, including previews of a range that are no delivery.

    Returns:
        Path, first project frame and saved plan of each file. The plan is `None` when the file starts at zero.
    """
    if route == "export_edit.changes":
        rows = report.get("previews", [])
    elif route == "export_edit.project" and "output" in report and "start" in report and not report.get("error"):
        rows = [report]
    else:
        video = rendered_video(route, report)
        return [(video, 0, None)] if video else []
    return [(row["output"], row["start"], row.get("plan") if row["start"] else None) for row in rows]


async def review_windows(windows, sample, limit):
    """Collect independent windows in request order, including deferred review evidence."""
    import anyio

    if len(windows) == 1:
        return await sample(windows[0])
    results = [None] * len(windows)
    workers = anyio.Semaphore(limit)

    async def collect(index, window):
        async with workers:
            try:
                results[index] = await sample(window)
            except Exception as error:
                results[index] = error

    async with anyio.create_task_group() as group:
        for index, window in enumerate(windows):
            group.start_soon(collect, index, window)
    parts, pending = [], []
    for result in results:
        if isinstance(result, Exception):
            raise result
        media, evidence = result
        parts.extend(media)
        pending.extend(evidence)
    return parts, pending


class RenderReview:
    """Keep hook bindings local to each connection. Never guess between overlapping turns."""

    def __init__(self, server):
        self.server = server
        self.connections = WeakKeyDictionary()
        self.hooked = WeakSet()
        self.started = time.time_ns()
        self.edit_start = WeakKeyDictionary()
        self.pending = WeakKeyDictionary()  # Scope of an announced edit before its first full render.

    def connection(self):
        """Return the transport session of the current call."""
        try:
            return self.server.get_context().session
        except ValueError:
            # In-process FastMCP calls have no transport session.
            return self.server

    def _turns(self):
        return self.connections.setdefault(self.connection(), {})

    def _drop_manual(self):
        turns = self._turns()
        for run in [run for run, turn in turns.items() if turn.manual]:
            del turns[run]

    def targeted_offer(self, workspace, scope):
        """Offer components after a successful targeted snapshot without review passes."""
        turn = self.capture()
        if turn is _AMBIGUOUS or (getattr(turn, "scope", None) or scope) != "targeted":
            return {}
        return self._offer(workspace)

    def _offer(self, workspace):
        connection = self.connection()
        boundary = time.time_ns()
        result = library_offers.attach(workspace, self.edit_start.get(connection, self.started))
        self.edit_start[connection] = boundary
        return result

    def workflow(self, workspace, options):
        """Fill in the key of the only turn on this connection, and bind a run started without a hook."""
        op, turn = options.get("op"), self.capture()
        if op in ("start", "status", "pause", "advance") and options.get("run") is None and isinstance(turn, _Turn):
            # A finished manual run makes room for the next edit on a long-lived connection.
            if op != "start" or not turn.manual or edit_workflow.is_active(workspace, turn.run):
                options = dict(options, run=turn.run)
        keyless = op == "start" and options.get("run") is None
        result = edit_workflow.workflow(workspace, options)
        connection = self.connection()
        if op == "announce" and options.get("title"):
            self.edit_start[connection] = time.time_ns()
            if connection not in self.hooked:
                self._drop_manual()
                self.pending[connection] = None
        if op == "publish":
            # Editing a snapshot's caption must not open a new pass on an older file.
            source = (workspace.root / options["video"]).resolve()
            if source != workspace.root / result["video"]:
                result = self._register(workspace, turn, options.get("task_scope"), result,
                                        options["video"], options.get("live_project"))
        ready = op == "advance" and result.get("status") == "complete"
        if op == "publish" and turn is not _AMBIGUOUS and "review_workflow" not in result:
            ready = not isinstance(turn, _Turn) or not edit_workflow.is_active(workspace, turn.run)
        if ready and turn is not _AMBIGUOUS:
            result.update(self._offer(workspace))
        if keyless and turn is not _AMBIGUOUS:
            self._drop_manual()
            self._turns()[result["run"]] = _Turn(result["run"], "full_edit", manual=True)
        if result.get("audio_windows") and not hears(self.connection()):
            result = dict(result, audio_evidence=UNHEARD)
        return result

    def event(self, options, result):
        event = edit_workflow.Event.model_validate(options)
        if event.event == "SessionStart":
            return
        self.hooked.add(self.connection())
        self._drop_manual()
        turns = self._turns()
        if event.event == "UserPromptSubmit":
            self.edit_start[self.connection()] = time.time_ns()
            turns.setdefault(event.run, _Turn(event.run))
        elif result.get("decision") != "block":
            turns.pop(event.run, None)

    def capture(self):
        """Capture identity before rendering, including across a long await."""
        turns = self._turns()
        if len(turns) > 1:
            return _AMBIGUOUS
        return next(iter(turns.values()), None)

    def visual_session(self):
        """Return the hashed hook session, suppressing sharing across ambiguous turns."""
        turn = self.capture()
        if turn is _AMBIGUOUS:
            return ""
        return turn.run[:16] if turn else None

    async def sample(self, jobs, actions, action, options, *, pending=None):
        """Credit only actual media returned for the current baseline."""
        import anyio

        turn = self.capture()
        args = dict(options)
        run = args.pop("run", None)
        if isinstance(turn, _Turn):
            if run is not None and run != turn.run and not turn.manual:
                raise ValueError("Use the current turn key for media review")
            run = edit_workflow.Control(op="status", run=run or turn.run).run
        elif run is not None:
            run = edit_workflow.Control(op="status", run=run).run
            if turn is _AMBIGUOUS and run not in self._turns():
                raise ValueError("Unknown turn key for this connection")
        name = args.get("video" if action == "frames" else "path")
        if not run or not isinstance(name, str):
            return await actions.call("review_edit", action, args)
        if action == "frames":
            path = jobs.workspace.video(name, allow_generated=True)
        else:
            # Listening copies and shared assets need no workflow credit.
            try:
                path = jobs.workspace.video(name, allow_generated=True)
            except (ValueError, OSError):
                return await actions.call("review_edit", action, args)
        signature = edit_workflow.frame_signature(path)
        result = await actions.call("review_edit", action, args)
        indices = window = None
        if action == "frames" and any(part.type == "image" and part.data for part in result):
            indices = json.loads(result[0].text).get("frame_indices")
        elif action == "listen":
            for part in result:
                if part.type == "audio" and part.data and part.mimeType == "audio/wav":
                    with wave.open(io.BytesIO(base64.b64decode(part.data))) as wav:
                        rate = wav.getframerate()
                        first = round(float(args["start"]) * rate)
                        window = [first / rate, (first + wav.getnframes()) / rate]
                    break
        if indices or window:
            evidence = (jobs.workspace, run, path, signature, indices, window)
            if pending is None:
                await anyio.to_thread.run_sync(edit_workflow.record_samples, *evidence)
            else:
                pending.append(evidence)
        return result

    async def sync(self, jobs, actions, request):
        """Return simultaneous evidence and defer review credit until both streams succeed."""
        import anyio

        path = jobs.workspace.video(request.video, allow_generated=True)
        signature = edit_workflow.frame_signature(path)

        async def sample(bounds):
            start, end = bounds
            window = request.model_copy(update={"start": start, "end": end, "ranges": None})
            evidence = []
            return await self._window(jobs, actions, window, evidence), evidence

        windows = request.ranges or [(request.start, request.end)]
        if len(windows) == 1:
            parts, pending = await sample(windows[0])
        else:
            from clipflow.editing.review.video_inspection import review_decoder_threads

            token = review_decoder_threads.set(4)
            try:
                parts, pending = await review_windows(windows, sample, limit=3)
            finally:
                review_decoder_threads.reset(token)
        if edit_workflow.frame_signature(path) != signature:
            raise ValueError("Video changed during review")
        if pending:
            await anyio.to_thread.run_sync(edit_workflow.record_sample_batch, pending)
        return parts

    async def _window(self, jobs, actions, request, pending):
        import anyio
        from mcp.types import BlobResourceContents, EmbeddedResource, TextContent

        from clipflow.editing.project.iteration import native_excerpt

        start, end = request.start, request.end
        times = [start + i * (end - start) / request.frames for i in range(request.frames)]
        args = {"run": request.run}
        results = {}
        context = {}

        async def collect(key, operation, *params):
            try:
                results[key] = await operation(*params)
            except Exception as error:
                results[key] = error

        async def sample(action, options):
            evidence = []
            if action == "frames" and not request.native and not hears(self.connection()):
                options["timestamps"], hints = await anyio.to_thread.run_sync(
                    sync_context, jobs.workspace, request.video, start, end, times
                )
                context.update(hints)
            parts = await self.sample(jobs, actions, action, options, pending=evidence)
            return parts, evidence

        async with anyio.create_task_group() as group:
            group.start_soon(collect, "frames", sample, "frames", dict(args, video=request.video, timestamps=times))
            group.start_soon(collect, "listen", sample, "listen", dict(args, path=request.video, start=start, end=end))
            if request.native:
                group.start_soon(collect, "native", anyio.to_thread.run_sync, native_excerpt, jobs.workspace, request)

        # Keep error priority and review credit independent of completion order.
        for key in ("frames", "listen"):
            if isinstance(results.get(key), Exception):
                raise results[key]
        pictures, visual = results["frames"]
        sound, audio = results["listen"]
        if not any(p.type == "image" for p in pictures) or not any(p.type == "audio" for p in sound):
            raise ValueError("Both visual and sound evidence are required")
        if context:
            sound = await anyio.to_thread.run_sync(measure_sound, sound, context)
        parts = [TextContent(type="text", text=json.dumps(dict(
            file=request.video, seconds=[start, end], native=request.native,
            evidence="Same-window samples. Playback not verified.",
        ))), *pictures, *sound]
        if request.native:
            from hashlib import sha256

            data = results["native"]
            if isinstance(data, Exception):
                raise data
            parts.append(EmbeddedResource(type="resource", resource=BlobResourceContents(
                uri=f"clipflow://review/{sha256(data).hexdigest()}.mp4", mimeType="video/mp4",
                blob=base64.b64encode(data).decode("ascii"),
            )))
        pending.extend(visual)
        pending.extend(audio)
        return parts

    async def attach(self, jobs, turn, scope, route, result):
        """Attach review status only after the host returns a completed video."""
        import anyio

        connection = self.connection()
        automatic = scope == "full_edit" or connection in self.pending
        if turn is None:
            if connection in self.hooked:
                return result
            if automatic:
                scope = self.pending.get(connection) or scope
                self.pending[connection] = scope
            if scope == "targeted" or (route not in _DRAFT_ROUTES and not automatic):
                return result
        report = result if isinstance(result, dict) else json.loads(result[0].text)
        if route == "preview_edit" and report.get("state") == "rendering":
            if isinstance(turn, _Turn) and turn.scope is None and scope:
                turn.scope = scope
            return result
        video = rendered_video(route, report)
        if not video:
            return result
        if turn is None and not automatic:
            return dict(report, review_workflow=dict(
                status="available", baseline=video, next='For a full edit, review and improve the first draft '
                'that has its intended sound: review_edit(action="workflow", options={"op":"start","baseline":'
                "<this file>}) without run, then follow next. Skip it for a targeted fix."))
        return await anyio.to_thread.run_sync(self._register, jobs.workspace, turn, scope, report, video)

    def _register(self, workspace, turn, scope, report, video, live_project=None):
        """Bind a full render or custom publication without guessing between turns."""
        if turn is _AMBIGUOUS:
            return dict(report, review_workflow=dict(
                status="unbound", next="Multiple turns on this connection. Start review_edit.workflow "
                "explicitly with your turn key and rendered file."))
        if turn is None:
            scope = self.pending.get(self.connection()) or scope
            if self.connection() in self.hooked or scope == "targeted":
                return report
            turns = self._turns()
            turn = next(iter(turns.values()), None) or _Turn(uuid4().hex, manual=True)
            turns[turn.run] = turn
        if self._turns().get(turn.run) is not turn:
            return report
        if turn.scope is None:
            turn.scope = scope or "full_edit"
        if turn.scope == "targeted":
            return report
        try:
            review = edit_workflow.register_render(workspace, turn.run, video, report, live_project)
        except (OSError, ValueError, sqlite3.Error) as exc:
            # A journal failure must not lose the path of a successful render.
            review = dict(run=turn.run, status="unbound", error=str(exc),
                          next="Check review_edit.workflow status before delivery. Report missing review.")
        return dict(report, review_workflow=review)
