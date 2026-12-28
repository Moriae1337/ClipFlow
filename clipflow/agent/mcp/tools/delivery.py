"""Draft, review and export an edit."""

import json
import logging
import math
from pathlib import PurePath
from typing import Annotated, Literal

from anyio.to_thread import run_sync
from pydantic import BaseModel, Field, model_validator

from clipflow.agent import edit_defaults, edit_workflow
from clipflow.agent.mcp.render_review import TaskScope, rendered_files, review_windows
from clipflow.agent.mcp.replies import agent_words, compact_report, with_sheets
from clipflow.agent.mcp.tools.sound import rename_option
from clipflow.core.contracts.media import EXCERPT_SECONDS, LISTEN_SECONDS, MAX_REVIEW_WINDOWS, MEASURE_SECONDS
from clipflow.core.contracts.project import WaitSeconds
from clipflow.editing.review import review_memory
from clipflow.editing.review.video_inspection import REVIEW_FRAMES

logger = logging.getLogger(__name__)


def _valid_pairs(ranges):
    return (isinstance(ranges, list) and 1 <= len(ranges) <= MAX_REVIEW_WINDOWS
            and all(isinstance(pair, list) and len(pair) == 2 for pair in ranges))


def _review_windows(action, options):
    """Keep file times absolute and limit each listening copy to five seconds."""
    args = dict(options)
    if action == "frames":
        rename_option(args, "path", "video")
        rename_option(args, "seconds", "timestamps")
        return [args]
    if "ranges" in args:
        ranges = args.pop("ranges")
        if set(args) - {"path", "run"} or not _valid_pairs(ranges):
            raise ValueError("Use path, optional run and one to three [start, end] pairs")
        return [
            window for start, end in ranges
            for window in _review_windows(action, dict(args, start=start, end=end))
        ]
    if "start" not in args or not {"end", "duration"}.intersection(args):
        return [args]
    start = float(args["start"])
    if "duration" in args:
        if "end" in args:
            raise ValueError("Supply end or duration, not both.")
        args["end"] = start + float(args.pop("duration"))
    end = float(args["end"])
    if not (math.isfinite(end) and 0 <= start < end and end - start <= LISTEN_SECONDS):
        raise ValueError(f"Choose a positive audio window of at most {LISTEN_SECONDS} seconds.")
    count = math.ceil((end - start) / EXCERPT_SECONDS)
    edges = [start + (end - start) * i / count for i in range(count)] + [end]
    return [dict(args, start=a, end=b) for a, b in zip(edges, edges[1:])]


async def _review_samples(jobs, actions, reviews, action, options):
    """Return frames or listening copies and record them as review evidence."""
    windows = _review_windows(action, options)
    if "ranges" not in options:
        return [part for window in windows for part in await reviews.sample(jobs, actions, action, window)]

    async def listen(window):
        evidence = []
        return await reviews.sample(jobs, actions, action, window, pending=evidence), evidence

    parts, pending = await review_windows(windows, listen, limit=3)
    # A failure in a later excerpt must not credit undelivered audio.
    for evidence in pending:
        await run_sync(edit_workflow.record_samples, *evidence)
    return parts


async def _measure_ranges(actions, options):
    """Measure one to three windows of a file in order."""
    options = dict(options)
    spans = options.pop("ranges")
    if options.keys() & {"start", "end", "marks"} or not _valid_pairs(spans):
        raise ValueError("Use ranges with one to three [start, end] windows and no start, end or marks")
    return {"windows": [await actions.call("review_edit", "measure", dict(options, start=start, end=end))
                        for start, end in spans]}


async def _review_file(jobs, actions, reviews, action, options):
    """Review any file or saved comparison, everything except the cut check itself."""
    from clipflow.editing.project.iteration import Sync, Timeline, timeline

    workspace = jobs.workspace
    if action == "sync":
        return await reviews.sync(jobs, actions, Sync.model_validate(options))
    if action == "timeline":
        return await run_sync(timeline, workspace, Timeline.model_validate(options))
    if action == "workflow":
        result = await run_sync(reviews.workflow, workspace, options)
        if options.get("op") == "event":
            reviews.event(options, result)
        if "sheets" in result:
            return with_sheets(result, "drawing", "the clean frame first, then with the user's drawing")
        return result
    if action in ("frames", "listen"):
        return await _review_samples(jobs, actions, reviews, action, options)
    if action in review_memory.ACTIONS:
        result = await run_sync(review_memory.review_iteration, workspace, action, options)
        if action == "compare":
            return with_sheets(result, "comparison", "1 baseline, 2 candidate, video seconds")
        return result
    if action == "measure" and "ranges" in options:
        return await _measure_ranges(actions, options)
    return await actions.call("review_edit", action, options)


async def _changed_ranges(jobs, reviews, task_scope, options):
    """Render only what a revision changed, and queue the review of a preview that covers everything."""
    from clipflow.editing.project.iteration import Changes, changed_ranges

    turn = reviews.capture()
    result = await run_sync(changed_ranges, jobs.workspace, Changes.model_validate(options))
    for item in result["previews"]:
        if item["start"] == 0 and item["end"] == result["total"]:
            item.update(await reviews.attach(jobs, turn, task_scope, "export_edit.project",
                                             dict(item, total=result["total"])))
    return result


async def _project_plan(jobs, options):
    """Turn the ways to name a project into one plan.

    Returns:
        The operation's options, whether to save the plan, notes on the format filled into a saved plan and
        the warnings of a carried-over cut, or `None` without one.
    """
    from clipflow.editing.project.project_revision import prepare_revision, revise_clips

    options, save_plan, notes, warnings = dict(options), False, {}, None
    size, rate = options.pop("user_size", None), options.pop("user_fps", None)
    if options.get("save_plan") is True:
        # The snapshot stores every field, so fill the omitted ones before it is written.
        options["plan"], notes = await run_sync(
            edit_defaults.fill_project, jobs.workspace, options.get("plan"))
    if "save_plan" in options or "adjustments" in options:
        options, save_plan = await run_sync(prepare_revision, jobs.workspace, options)
    if "clip_updates" in options:
        options = dict(options)
        plan = await run_sync(revise_clips, jobs.workspace, options.get("plan"), options.pop("clip_updates"))
        options["plan"] = plan.model_dump(mode="json")
    if "cut" in options or "cuts" in options:
        if "plan" in options:
            raise ValueError("Give plan or cut/cuts, not both")
        options = dict(options)
        source = await run_sync(jobs.cut_audio_plan, options.pop("cut", None), options.pop("cuts", None))
        options["plan"] = {"edit": source["edit"]}
        if not options.get("audio_lock"):
            options["plan"]["audio"] = source["plan"]
        warnings = source["warnings"]
    if size or rate:
        plan, spoken = await run_sync(edit_defaults.user_format, jobs.workspace, options.get("plan"), size, rate)
        start, end = edit_defaults.output_range(spoken, options.get("start", 0), options.get("end"))
        options, notes = dict(options, plan=plan, start=start, end=end), {**notes, **spoken}
    return options, save_plan, notes, warnings


def _as_dict(result):
    """Read a report that may already be wrapped in a text block."""
    return dict(result) if isinstance(result, dict) else json.loads(result[0].text)


async def _export(jobs, actions, reviews, render, action, options, task_scope, summary):
    """Run one export action and return its report."""
    if action == "project":
        return await _export_project(jobs, actions, render, options, task_scope, summary)
    if summary:
        raise ValueError("Summary is available for project exports only")
    if action == "changes":
        return await _changed_ranges(jobs, reviews, task_scope, options)
    if action == "deliver":
        from clipflow.editing.project.iteration import Delivery, deliver

        return await run_sync(deliver, jobs.workspace, Delivery.model_validate(options))
    if action in ("timeline", "enhance") and options.get("preview") is None:
        return await render("export_edit", action, options, task_scope)
    return await actions.call("export_edit", action, options)


async def _export_project(jobs, actions, render, options, task_scope, summary):
    """Check, save or render a project and report it with the result first."""
    options, save_plan, notes, warnings = await _project_plan(jobs, options)
    if warnings is not None:
        result = dict(_as_dict(await render("export_edit", "project", options, task_scope)), handoff_warnings=warnings)
    elif options.get("preview") is None:
        result = await render("export_edit", "project", options, task_scope)
    else:
        result = await actions.call("export_edit", "project", options)
    if save_plan:
        from clipflow.editing.project.project_revision import save_preflight

        report = _as_dict(result)
        report["plan"] = await run_sync(save_preflight, jobs.workspace, options["plan"])
        result = report
    if notes:
        result = dict(_as_dict(result), **notes)
    if summary:
        result = _as_dict(result)
        if "blocks" in result and result.get("output"):
            blocks = result.pop("blocks")
            result["block_count"] = len(blocks)
            result["cached_blocks"] = sum(bool(block.get("cached")) for block in blocks)
            result["report"] = PurePath(result["output"]).with_name("report.json").as_posix()
            mix = result.get("mix")
            if isinstance(mix, dict) and isinstance(mix.get("events"), list) and len(mix["events"]) > 8:
                details = mix.copy()
                events = details.pop("events")
                details["event_count"] = len(events)
                details["event_warnings"] = [
                    event for event in events if event.get("trimmed") or event.get("source_short")
                ]
                result["mix"] = details
    return compact_report(result)


class Check(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    """Evidence of a new render, in project seconds."""

    frames: list[Annotated[float, Field(ge=0)]] = Field(default_factory=list, max_length=REVIEW_FRAMES)
    sync: list[list[float]] = Field(default_factory=list, max_length=MAX_REVIEW_WINDOWS)
    measure: list[list[float]] = Field(default_factory=list, max_length=MAX_REVIEW_WINDOWS)

    @model_validator(mode="after")
    def check_windows(self):
        for name, limit in (("sync", EXCERPT_SECONDS), ("measure", MEASURE_SECONDS)):
            if any(len(pair) != 2 or pair[0] < 0 or not 0 < pair[1] - pair[0] <= limit for pair in getattr(self, name)):
                raise ValueError(f"Use {name} pairs [start, end] of up to {limit} seconds")
        if not (self.frames or self.sync or self.measure):
            raise ValueError("Give check frames, sync or measure")
        return self

    def within(self, start, end):
        """Move the part of the request inside a file from project seconds to that file's clock."""
        def cut(windows):
            pairs = [[max(a, start) - start, min(b, end) - start] for a, b in windows]
            return [pair for pair in pairs if pair[1] > pair[0]]

        times = [time - start for time in self.frames if start <= time < end]
        found = dict(frames=times, sync=cut(self.sync), measure=cut(self.measure))
        return {name: values for name, values in found.items() if values}

    def outside(self, spans):
        """Return the requested frames and windows that no file covers."""
        def missing(windows):
            return [pair for pair in windows if not any(pair[0] < end and pair[1] > start for start, end in spans)]

        times = [time for time in self.frames if not any(start <= time < end for start, end in spans)]
        missed = dict(frames=times, sync=missing(self.sync), measure=missing(self.measure))
        return {name: values for name, values in missed.items() if values}


def _file_bounds(workspace, video, frame, plan):
    """Return the project seconds a rendered file covers."""
    from clipflow.core.plans import load_project_plan
    from clipflow.source.scenes.motion_analysis import read_video_timing

    start = frame / load_project_plan(workspace, plan).fps if frame else 0
    return start, start + read_video_timing(str(workspace.video(video, allow_generated=True))).duration


async def _with_check(jobs, actions, reviews, route, result, check):
    """Append the requested evidence to a render's reply, with the same review credit as a separate look.

    A failed look is reported beside the finished render, because raising would lose its path.
    """
    from mcp.types import TextContent

    from clipflow.editing.project.iteration import Sync

    if not isinstance(result, list):
        result = [TextContent(type="text", text=result if isinstance(result, str) else compact_report(result))]
    rows, media, spans = [], [], []
    for video, frame, plan in rendered_files(route, _as_dict(result)):
        row = dict(file=video)
        rows.append(row)
        try:
            start, end = await run_sync(_file_bounds, jobs.workspace, video, frame, plan)
        except Exception as error:
            row["error"] = str(error)
            continue
        spans.append((start, end))
        wanted = check.within(start, end)
        # Every time shown below is on the clock of its file.
        row.update(project_seconds=[start, end], file_seconds=wanted)
        for name, values in wanted.items():
            try:
                if name == "frames":
                    parts = await reviews.sample(jobs, actions, name, dict(video=video, timestamps=values))
                elif name == "sync":
                    parts = await reviews.sync(jobs, actions, Sync(video=video, ranges=values))
                else:
                    report = await _measure_ranges(actions, dict(path=video, ranges=values))
                    parts = [TextContent(type="text", text=compact_report(report))]
            except Exception as error:
                logger.warning("No %s of %s: %s", name, video, error)
                row.setdefault("errors", {})[name] = str(error)
            else:
                media.extend(parts)
    head = dict(check=rows) if rows else dict(check="Nothing was rendered, so there was nothing to check.")
    if spans and (missed := check.outside(spans)):
        head["outside_the_render"] = missed
    return [*result, TextContent(type="text", text=compact_report(head)), *media]


def register_delivery(server, jobs, actions, reviews, render, local):
    """Bind draft, review and export tools.

    Returns:
        The review handler, which scoped inspection also offers.
    """
    @server.tool(structured_output=False, annotations=local)
    async def preview_edit(plan: str | None = None, plans: list[str] | None = None, source_effects: bool = False,
                           keep: list[dict] | None = None, duck_db: float | None = None,
                           task_scope: TaskScope | None = None, wait_seconds: WaitSeconds = 0):
        """Render checked trial plan or ordered plans. Use wait_seconds=90 while rendering, then review_edit.

        Music dips under lines by duck_db (default -4, 0 for none). No closing fade or scene sound: use mix_audio.
        """
        turn = reviews.capture()

        def preview():
            return jobs.apply_cut(plan, source_effects, plans=plans, keep=keep, duck_db=duck_db)

        result = await run_sync(preview)
        if wait_seconds and result.get("state") == "rendering":
            if await run_sync(jobs.wait_for_cut, result["plans"], wait_seconds):
                result = await run_sync(preview)
        result = agent_words(result)
        if "look_final_args" in result:
            result["review_args"] = result.pop("look_final_args")
            result["next"] = "Call review_edit with review_args and check the rendered file with sound."
        return await reviews.attach(jobs, turn, task_scope, "preview_edit", result)

    @server.tool(structured_output=False, annotations=local)
    async def review_edit(
        plan: str | None = None, plans: list[str] | None = None, answer: dict | None = None,
        action: Literal["cut", "listen", "measure", "frames", "compare", "record", "memory", "workflow",
                        "sync", "timeline"] = "cut",
        options: dict | None = None,
    ):
        """Review preview_edit using its original trial paths. Omit answer to see frames and questions.

        For any file use listen (path, start, end or duration, up to 15 s in 5 s parts), measure (up to 30 s), or frames
        (video, timestamps). Batch listen with path and ranges=[[0,15],[15,30],[30,42]] instead of start/end.
        Sync pairs frames and audio for video with start/end or up to three ranges (5 s each).
        Set native=true for an embedded MP4 with one start/end window.
        Timeline uses options.plan and optional beats in song seconds. Check next_offset.
        Include options.run for manual or reconnected workflows. Do not claim unheard audio.
        Compare aligned renders with baseline, candidate, focus, intent and 2-4 timestamps.
        Workflow op=advance takes stage, outcome=compared, comparison, choice (baseline/candidate/tie/retry),
        observation and next_change for retry. Outside a workflow use record.
        Resume with memory (baseline, optional focus). These notes never approve a cut.
        Follow review_workflow.next. Use op=start with baseline for an unbound draft or custom limits.
        Register each external MP4 via op=publish with video and why (what changed, when and why).
        Pass run=turn key if a hook gave one, otherwise omit run and reuse the returned key.
        Zero means review only. Optional critique accepts text or a list of notes, global or local.
        Use edit_map for zero-based planned cuts. Read more via workflow status with map_offset=next_offset.
        Default refine then review. Use iterations instead of max_iterations for an exact count.
        Exact cycles continue automatically after verified. Otherwise use next_goal to continue.
        Use workflow op=feedback without a run to list Live notes or send id, version, status and reply.
        For a nested Live project pass its workspace-relative live_project directory on feedback and start.
        """
        if action != "cut":
            if any(x is not None for x in (plan, plans, answer)):
                raise ValueError("File review uses options alone")
            return await _review_file(jobs, actions, reviews, action, options or {})
        if options is not None:
            raise ValueError("Use plan or plans for cut review")
        result = agent_words(await run_sync(lambda: jobs.look_final(plan, plans, answer)))
        return with_sheets(result, "final", "frames of the rendered edit") if "sheets" in result else result

    @server.tool(structured_output=False, annotations=local)
    async def export_edit(options: dict, action: str = "project", task_scope: TaskScope | None = None,
                          summary: bool = False):
        """Preflight options.plan (project or JSON path). Use save_plan=true for inline plans, then
        render=true with the returned path. On saved plans replace adjustments or pass clip_updates
        (index, source_start/end, speed, time_map, interpolation, effect_stack, framing). Keep duration fixed.
        Use changes with plan and clip_updates for local renders and compare=true for A/B.
        audio_lock pins audio. summary=true keeps block and long mix traces in report.json.
        cut or cuts carry preview_edit picture and mix. Timeline takes composition. Enhance takes
        video and enhancement. Deliver copies output/mcp video to output/final (filename).
        On request user_fps or user_size=[w,h] reformats a plan, keeping its timing.
        Full renders queue review. For targeted fixes set task_scope="targeted" on the first one.
        check={frames:[2],sync:[[2,4]],measure:[[0,9]]} (project seconds) shows the render.
        """
        options = dict(options)
        check = options.pop("check", None)
        # A bad request must fail before a long render, not after it.
        wanted = None if check is None else Check.model_validate(check)
        if wanted and action == "deliver":
            raise ValueError("Check a render, then deliver it")
        result = await _export(jobs, actions, reviews, render, action, options, task_scope, summary)
        if wanted is None:
            return result
        return await _with_check(jobs, actions, reviews, f"export_edit.{action}", result, wanted)

    return review_edit
