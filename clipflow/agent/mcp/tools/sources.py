"""Look at footage, songs and this computer's capabilities."""

import json
from typing import Annotated, Literal, Optional

import anyio
from pydantic import Field
from pydantic_core import to_json

from clipflow.agent.mcp.guides import context_report
from clipflow.agent.mcp.replies import agent_words, compact_report, shot_table, with_sheets

WaitSeconds = Annotated[float, Field(ge=0, le=120)]


async def _lines(jobs, actions, video, start, end, wait_seconds, options):
    """Search spoken lines, waiting for the transcript when asked."""
    for name, value in (("start", start), ("end", end)):
        if value is not None and options.setdefault(name, value) != value:
            raise ValueError(f"Give {name} once")
    if wait_seconds:
        state = await anyio.to_thread.run_sync(lambda: jobs.prepare_source(video, wait_seconds=wait_seconds))
        if state["state"] != "done":
            return state
    return await _routed(actions, "lines", video, options)


async def _routed(actions, action, video, options):
    """Forward an action to its operation with the video named once."""
    if "video" in options:
        raise ValueError("Give video once at the top level")
    return await actions.call("inspect_scene", action, dict(options, video=video))


async def _reel(actions, video, options):
    """Review ordered ranges of one video as a single reel."""
    if "video" in options:
        raise ValueError("Give video once at the top level")
    ranges = options.get("ranges", [])
    if not isinstance(ranges, list) or any(
            not isinstance(item, dict) or item.get("video", video) != video for item in ranges):
        raise ValueError("Use ranges from the selected video")
    return await actions.call("inspect_scene", "reel", dict(options, ranges=[dict(item, video=video) for item in ranges]))


async def _prepare(jobs, video, wait_seconds, options):
    """Prepare shots, speech and optional music, with an overview table when asked."""
    from clipflow.editing.project.iteration import Prepare, prepare

    if "video" in options:
        raise ValueError("Give video once at the top level")
    # The tool offers wait_seconds beside prepare, so accept it there as well as in options.
    if wait_seconds:
        if options.get("wait_seconds", wait_seconds) != wait_seconds:
            raise ValueError("Give wait_seconds once")
        options["wait_seconds"] = float(wait_seconds)
    report = await anyio.to_thread.run_sync(prepare, jobs, video, Prepare.model_validate(options))
    if "overview" in report:
        report["overview"] = shot_table(report["overview"])
        report["overview"].pop("sheets", None)
    return report


async def _look_at_shots(jobs, video, selected, listed, early):
    """Look at chosen shots: one shot large, several as one strip per row of a shared sheet.

    Args:
        listed: Whether the shots came as a list; a failed shot is then reported instead of raised.
        early: Whether speech is still being transcribed.
    """
    from contextlib import nullcontext

    from clipflow.editing.review.source_look import inspection_batch, shared_sheet

    several = len(selected) > 1
    view = dict(size="strip", frames=4) if several else dict(size="large")
    looks: dict = {}
    limit = anyio.CapacityLimiter(4)  # Each look decodes its own range of the source.

    async def look(key):
        try:
            looks[key] = await anyio.to_thread.run_sync(
                lambda: jobs.look_shot(video, shot=key, inspect_motion=True, inspect_repeats=True, **view),
                limiter=limit)
        except Exception as exc:
            looks[key] = exc  # Raised or reported below, in the order asked.

    parts, strips = [], []
    with inspection_batch(shots=True) if several else nullcontext():
        await look(selected[0])  # Reads the shared source records once for the others.
        async with anyio.create_task_group() as group:
            for item in selected[1:]:
                group.start_soon(look, item)
        for item in selected:
            result = looks[item]
            if isinstance(result, Exception):
                if not listed or not isinstance(result, (ValueError, OSError)):
                    raise result
                result = {"shot": item, "error": str(result), "sheets": []}
            if early and "lines" in result:
                result.update(lines=None, transcript="preparing")  # An empty list would read as silence.
            if several and result["sheets"]:
                strips.append((item, result["sheets"][0]))
                result["sheets"] = []
            parts.extend(with_sheets(agent_words(result), f"shot {item}" if listed else "shot"))
    if strips:
        # Separate pictures cost several times more to look at than one shared sheet.
        sheet = await anyio.to_thread.run_sync(shared_sheet, [strip for _, strip in strips])
        rows = [item for item, _ in strips]
        parts.extend(with_sheets({"rows": rows, "sheets": [sheet]}, "shots", "one row per shot, top to bottom"))
    return parts


async def _look_at_range(jobs, video, start, end, include_frames, table, early):
    """Look at every shot between two source seconds, as rows or as one table."""
    result = await anyio.to_thread.run_sync(lambda: jobs.look_source(video, start, end, include_frames=include_frames))
    if early:
        result["transcript"] = "preparing"
    if table:
        result = shot_table(result)
        if not include_frames:
            from mcp.types import TextContent

            result.pop("sheets")
            return [TextContent(type="text", text=json.dumps(result, separators=(",", ":")))]
    return with_sheets(result, "look")


async def _view(jobs, video, start, end, include_frames, shot, shots, wait_seconds, table):
    """Show chosen shots or a source range once its shots are known."""
    if shots is not None and (shot is not None or len(set(shots)) != len(shots)):
        raise ValueError("Use shots alone with distinct shot IDs")
    selected = shots if shots is not None else [shot] if shot is not None else []
    if selected:
        if any(not item.strip() for item in selected) or start is not None or end is not None or not include_frames:
            raise ValueError("Give a nonempty shot ID alone with frames enabled")
    elif start is None and end is None and not include_frames:
        # Agents first ask for the shot table of the whole source.
        table = True
        start, end = 0, await anyio.to_thread.run_sync(jobs.source_seconds, video)
    elif start is None or end is None or not end > start:
        raise ValueError("Give start and end in source seconds. end must be after start")
    waiting = dict(wait_seconds=wait_seconds, until_shots=True) if wait_seconds else {}
    state = await anyio.to_thread.run_sync(lambda: jobs.prepare_source(video, **waiting))
    # Pictures need only the shots. Edits that waited here for speech too went on to find cuts themselves.
    early = state["state"] == "preparing" and "shots" in state
    if state["state"] != "done" and not early:
        return state
    if selected:
        return await _look_at_shots(jobs, video, selected, shots is not None, early)
    return await _look_at_range(jobs, video, start, end, include_frames, table, early)


def register_sources(server, jobs, actions, local, *, scoped=False):
    """Bind the tools that read footage, songs and this computer's capabilities."""
    @server.tool(structured_output=False, annotations=local)
    async def inspect_scene(
        video: str, start: float | None = None, end: float | None = None,
        include_frames: bool = True, shot: str | None = None,
        action: Literal["view", "lines", "streams", "reel", "prepare"] = "view", options: dict | None = None,
        wait_seconds: WaitSeconds = 0, table: bool = False,
        shots: Optional[Annotated[list[str], Field(min_length=1, max_length=16)]] = None,
    ):
        """View source seconds start/end. First view prepares shots, then transcript. Retry with wait_seconds=90.

        List all candidates in shots (one sheet). One shot shows large.
        table=true returns shot_columns and sheets. include_frames=false alone gives all shot rows.
        Prepare takes options.music and optional overview=[start,end]. Omit wait_seconds to study the song meanwhile.
        Lines and streams take video plus options. Reel uses video and ordered ranges. No playback implied.
        """
        if action == "view":
            if options is not None:
                raise ValueError("View uses direct arguments")
            return await _view(jobs, video, start, end, include_frames, shot, shots, wait_seconds, table)
        options = dict(options or {})
        lines = action == "lines"  # Display settings of a view are ignored there, since lines have no pictures.
        if (shot is not None or shots is not None or not lines and (
                start is not None or end is not None
                or action != "prepare" and (table or not include_frames or wait_seconds))):
            raise ValueError("Give video and options alone for this action")
        if lines:
            return await _lines(jobs, actions, video, start, end, wait_seconds, options)
        if action == "prepare":
            return await _prepare(jobs, video, wait_seconds, options)
        if action == "reel":
            return await _reel(actions, video, options)
        return await _routed(actions, action, video, options)

    @server.tool(structured_output=False)
    async def project_context(
        guide_for: str | None = None, action: str | None = None,
        guides: Optional[Annotated[list[str], Field(min_length=1, max_length=16)]] = None,
    ) -> str:
        """Capabilities or guides=['@picture','@audio'] for plans, ['@effects'] for VFX, ['@audition']
        for motion, masks, VFX and sound trials. Also tool.action[.Definition] (16 expanded), e.g. plan_cut.timing.
        Full schema: guide_for and action. Use guide_for='services' for credentials, 'health' for models,
        'python' for the SDK interpreter.
        """
        # Match FastMCP's JSON conversion without pretty-printing nested schemas.
        report = await context_report(jobs, actions, guide_for, action, guides, scoped=scoped, server=server)
        return to_json(report, fallback=str).decode()

    @server.tool(annotations=local)
    async def inspect_music(
        audio: str, start: float | None = None, end: float | None = None,
        action: Literal["structure", "cues"] = "structure", options: dict | None = None,
    ):
        """Song structure or timing in seconds. Use start/end up to 90 s or options.ranges (max 3 x 30s).
        Structure with end alone starts at zero. Cues take start/end and optional view."""
        if action == "structure" and end is not None and start is None:
            start = 0
        if action == "cues":
            if start is None or end is None or (options and options.keys() & {"audio", "start", "end"}):
                raise ValueError("Give audio, start and end once at the top level")
            reply = await actions.call("inspect_music", action, dict(options or {}, audio=audio, start=start, end=end))
            return reply if isinstance(reply, dict) else json.loads(reply[0].text)
        if options is not None:
            from clipflow.agent.mcp.tools.scoped_inspection import Windows

            if start is not None or end is not None:
                raise ValueError("Use ranges without start or end")
            ranges = Windows.model_validate(options).ranges
            if any(len(pair) != 2 or not 0 <= pair[0] < pair[1] or pair[1] - pair[0] > 30 for pair in ranges):
                raise ValueError("Choose one to three [start, end] pairs of up to 30 seconds each")
            windows = [await anyio.to_thread.run_sync(jobs.look_song, audio, a, b) for a, b in ranges]
            return compact_report({"windows": windows})
        if start is not None and end is not None and 30 < end - start <= 90:
            cuts = [start, *(start + 30 * i for i in (1, 2) if start + 30 * i < end), end]
            windows = [await anyio.to_thread.run_sync(jobs.look_song, audio, a, b) for a, b in zip(cuts, cuts[1:])]
            return compact_report({"windows": windows})
        return compact_report(await anyio.to_thread.run_sync(jobs.look_song, audio, start, end))
