"""Narrow workspace inspection routes for clients with per-tool permission policies."""

import stat
from pathlib import PureWindowsPath
from typing import Literal, Optional

from anyio.to_thread import run_sync
from pydantic import BaseModel, Field
from pydantic_core import to_json

from clipflow.agent.mcp.replies import shot_table
from clipflow.core.contracts.media import (
    LISTEN_SECONDS,
    MAX_MEASURE_MARKS,
    MAX_REVIEW_WINDOWS,
    MEASURE_SECONDS,
)
from clipflow.editing.review.video_inspection import OVERVIEW_FRAMES


class Window(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class Measure(Window):
    reference: str | None = None
    marks: list[dict] | None = Field(default=None, max_length=MAX_MEASURE_MARKS)


class Windows(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    ranges: list[list[float]] = Field(min_length=1, max_length=MAX_REVIEW_WINDOWS)

    def checked(self, limit: float, message: str) -> list[list[float]]:
        if any(len(r) != 2 or not 0 <= r[0] < r[1] or r[1] - r[0] > limit for r in self.ranges):
            raise ValueError(message)
        return self.ranges


class ListeningDuration(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    start: float = Field(ge=0)
    duration: float = Field(gt=0, le=LISTEN_SECONDS)


class Frames(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    timestamps: list[float] = Field(min_length=1, max_length=OVERVIEW_FRAMES)


def _relative(ws, name):
    """Shorten an absolute workspace path as text, so that `_local` still sees every link on the way."""
    try:
        return PureWindowsPath(name).relative_to(PureWindowsPath(ws.root)).as_posix()
    except ValueError:
        return name


def _local(ws, name):
    """Reject protocol paths, devices, traversal and redirection before dispatch."""
    path = PureWindowsPath(name)
    if (not path.parts or path.anchor or ":" in name or "\\" in name or "\x00" in name
            or any(part in ("", ".", "..") or part.endswith((" ", "."))
                   or PureWindowsPath(part).is_reserved() for part in name.split("/"))
            or (name != "final.mp4" and path.parts[0] not in ("input", "output"))):
        raise ValueError("Use input/ or output/ workspace media or final.mp4 with forward slashes")
    current = ws.root
    for part in path.parts:
        current = current / part
        attrs = getattr(current.lstat(), "st_file_attributes", 0)
        if current.is_symlink() or attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Redirected media is not supported")
    if ws.contained(current) != current or not current.is_file() or current.stat().st_nlink > 1:
        raise ValueError("Expected a local regular file without links")
    return name


def _audible(ws, name):
    """Accept a recording of the shared sound library for listening, beside the local media."""
    if name.startswith("shared:sfx/"):
        ws.sound_effect(name)
        return name
    return _local(ws, name)


def _path(path, options):
    """Take the path from options when the call left it out at the top level."""
    options = dict(options)
    path = path or options.pop("path", None) or options.pop("video", None)
    if not isinstance(path, str):
        raise ValueError("Give path beside action, for example path='input/episode.mp4'")
    return path, options


def _window(options, limit, model=Window):
    window = model.model_validate(options)
    if not 0 < window.end - window.start <= limit:
        raise ValueError(f"Choose an increasing window of at most {limit} seconds")
    return window.model_dump(exclude_none=True)


def split_window(start, end, limit):
    """Fit one long request into the existing batch of at most three windows."""
    if end - start > MAX_REVIEW_WINDOWS * limit:
        raise ValueError(f"Choose up to three windows of at most {limit} seconds each")
    points = [start, *(start + n * limit for n in range(1, MAX_REVIEW_WINDOWS) if start + n * limit < end), end]
    return [list(pair) for pair in zip(points, points[1:])]


def _options(action, path, options):
    if action == "frames":
        values = Frames.model_validate(options)
        if min(values.timestamps) < 0:
            raise ValueError("Use nonnegative file seconds")
        return dict(video=path, **values.model_dump())
    if action == "sync":
        from clipflow.editing.project.iteration import Sync

        if set(options) - {"start", "end", "ranges", "frames"}:
            raise ValueError("Use start/end or ranges and optional frames")
        return Sync(video=path, **options).model_dump(exclude_none=True)
    if action == "listen" and "duration" in options:
        return dict(path=path, **ListeningDuration.model_validate(options).model_dump())
    if action == "listen" and "ranges" in options:
        spans = Windows.model_validate(options).checked(
            LISTEN_SECONDS, f"Use one to three [start, end] windows of up to {LISTEN_SECONDS} seconds")
        return dict(path=path, ranges=spans)
    span = _window(options, MAX_REVIEW_WINDOWS * LISTEN_SECONDS)
    if span["end"] - span["start"] > LISTEN_SECONDS:
        return dict(path=path, ranges=split_window(span["start"], span["end"], LISTEN_SECONDS))
    return dict(path=path, **span)


def _catalog(jobs, action, path, options):
    ws = jobs.workspace
    path = _relative(ws, path)
    if not path.startswith("input/"):
        raise ValueError("Use a prepared source under input/")
    _local(ws, path)
    if action == "song":
        if options:
            raise ValueError("Use song without options")
        return jobs.cached_song(path)
    from contextlib import nullcontext

    from clipflow.editing.review.source_look import inspection_batch

    options = dict(options)
    include_lines = options.pop("include_lines", False) if action == "shots" else False
    if type(include_lines) is not bool:
        raise ValueError("Use a boolean for include_lines")
    limit = 3600 if action == "shots" and not include_lines else 120
    if not options and not include_lines:
        duration = jobs.source_seconds(path)
        if action == "lines" and duration > limit:
            options = dict(ranges=split_window(0, duration, limit))
        else:
            options = dict(start=0, end=duration)
    if "ranges" in options:
        pairs = Windows.model_validate(options).ranges
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError("Expected [start, end] pairs")
        windows = [_window(dict(start=a, end=b), limit) for a, b in pairs]
    else:
        windows = [_window(options, limit)]
    if not ws.catalog().is_file():
        raise ValueError("Prepare this video with inspect_scene first")
    if action == "shots" and jobs.is_preparing(ws.video(path)):
        state = jobs.prepare_source(path, wait_seconds=90, until_shots=True)
        if state["state"] != "done" and "shots" not in state:
            return state
    results = []
    batch = inspection_batch(shots=action == "shots") if len(windows) > 1 or include_lines else nullcontext()
    with batch:
        for bounds in windows:
            if action == "lines":
                results.append(jobs.find_lines(path, **bounds))
            else:
                report = shot_table(jobs.look_source(path, **bounds, include_frames=False))
                report.pop("sheets", None)
                if include_lines:
                    report["lines"] = jobs.find_lines(path, **bounds)["lines"]
                results.append(report)
    return {"windows": results} if "ranges" in options else results[0]


def register_inspection(server, jobs, review_edit):
    """Reuse review validation and evidence recording without exposing workflow actions."""
    from mcp.types import ToolAnnotations

    local = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    @server.tool(structured_output=False, annotations=local)
    async def inspect_media(action: Literal["frames", "listen", "sync", "measure"], options: dict,
                            path: Optional[str] = None):
        """Sample input/ or output/ files or final.mp4 given as path. May record review evidence.

        Use file seconds. frames takes timestamps (1–16), or up to 96
        for one overview of small frames in time order. Other actions use start/end.
        Listen, sync and measure accept up to three ranges. Measure returns one report per range
        in order. Max seconds per window are
        15 for listen (start/end up to 45 s splits automatically), 5 for sync (optional frames count), 30 for measure.
        Empty measure options give full levels and the first 30 s. For one window give start,end and optional local reference and marks
        (preview_start, preview_end in file seconds). Listen also plays shared:sfx/ recordings.
        """
        path, options = _path(path, options)
        path = _relative(jobs.workspace, path)
        await run_sync(_audible if action == "listen" else _local, jobs.workspace, path)
        # Agents pass the review run key here as they do in review_edit. Measurements earn no review credit.
        run = options.pop("run", None)
        if action == "measure" and "ranges" in options:
            from mcp.types import TextContent

            from clipflow.sound.sound_review import inspect_audio_ranges

            spans = Windows.model_validate(options).ranges
            reports = await run_sync(inspect_audio_ranges, jobs.workspace, path, spans)
            return [TextContent(type="text", text=to_json(report).decode()) for report in reports]
        if action == "measure":
            options = _window(options or dict(start=0, end=MEASURE_SECONDS), MEASURE_SECONDS, Measure)
            if "reference" in options:
                name = _relative(jobs.workspace, options["reference"])
                options["reference"] = await run_sync(_local, jobs.workspace, name)
            return await review_edit(action=action, options=dict(path=path, **options))
        values = _options(action, path, options)
        if run is not None and action != "measure":
            values["run"] = run
        return await review_edit(action=action, options=values)

    @server.tool(structured_output=False, annotations=local)
    async def inspect_catalog(action: Literal["shots", "lines", "song"], path: Optional[str] = None,
                              options: Optional[dict] = None):
        """Read prepared local media. Give path under input/ and options.start/end in source seconds.

        Return shots (3600 s), lines (120 s), or song. Omit bounds for all shots or up to three line windows.
        For shots or lines, options.ranges accepts up to three [start, end] pairs in order.
        For shots, options.include_lines=true adds dialogue in the same request (120 s per range).
        May update local inspection logs. Check speech_known before relying on speech labels.
        """
        path, options = _path(path, options or {})
        result = await run_sync(_catalog, jobs, action, path, options)
        return to_json(result, fallback=str).decode()
