"""Voice, sound search, sound design and mixing."""

import json
from typing import Literal

import anyio

from clipflow.agent.mcp.render_review import TaskScope
from clipflow.agent.mcp.replies import compact_report


def rename_option(options, old, new):
    """Normalize an alternate field without discarding conflicting values."""
    if old in options:
        if new in options:
            raise ValueError(f"Supply only one of {old} and {new}.")
        options[new] = options.pop(old)


async def _listening_copies(actions, report):
    """Attach every take as ordered listening parts after the report."""
    from mcp.types import TextContent

    parts = [TextContent(type="text", text=json.dumps(report, ensure_ascii=False))]
    if "takes" in report:
        previews = [(row["name"], row["preview"]) for row in report["takes"]]
    else:
        previews = list(report["stems"].items())
    for name, path in previews:
        parts.append(TextContent(type="text", text=name))
        start = 0
        # One listening copy holds at most 5 s, so a longer take arrives in ordered parts.
        while start < report["duration"] - 1e-3:
            args = dict(path=path, start=start, end=min(start + 5, report["duration"]))
            parts.extend(await actions.call("review_edit", "listen", args))
            start += 5
    return parts


async def _separate_ranges(jobs, options):
    """Separate one to four source intervals in order, keeping finished ones when another fails."""
    from clipflow.sound.sound_timeline import separate_audio

    ranges = options["ranges"]
    if (set(options) - {"path", "ranges", "model"} or not isinstance(options.get("path"), str)
            or not isinstance(ranges, list) or not 1 <= len(ranges) <= 4
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(value) not in (int, float) for value in pair) for pair in ranges)):
        raise ValueError("Use path, optional model and one to four [start, end] ranges")
    takes = []
    for start, end in ranges:
        try:
            takes.append(await anyio.to_thread.run_sync(
                separate_audio, jobs.workspace, options["path"], start, end, options.get("model", "bandit")
            ))
        except (ValueError, OSError, RuntimeError, ImportError) as error:
            takes.append({"range": [start, end], "error": str(error)})
    if all("error" in take for take in takes):
        raise ValueError(takes[0]["error"])
    return {"takes": takes}


async def _separate(jobs, actions, options):
    """Separate one interval, trying models in turn when asked, or several ranges in order."""
    if "ranges" in options:
        return await _separate_ranges(jobs, options)
    if options.get("model") not in ("auto", "adaptive"):
        return await actions.call("prepare_audio", "separate", options)
    from clipflow.sound.sound_timeline import separate_audio

    if (set(options) != {"path", "start", "end", "model"} or not isinstance(options["path"], str)
            or any(type(options[key]) not in (int, float) for key in ("start", "end"))):
        raise ValueError("Use path, start, end and model")
    return await anyio.to_thread.run_sync(
        separate_audio, jobs.workspace, options["path"], options["start"], options["end"], options["model"]
    )


def register_sound(server, jobs, actions, render, local):
    """Bind voice, sound search, sound design and mixing tools."""
    from mcp.types import ToolAnnotations

    last_sound_folders = None

    @server.tool(structured_output=False, annotations=local)
    async def prepare_audio(
        options: dict,
        action: Literal["compare", "separate", "align", "revise", "voices", "narrate"] = "compare",
    ):
        """Compare path,start,end (source seconds, up to 10 s). Hear original + dry stems=["effects"]
        or ["speech","demucs_vocals"]. Omit stems for matched mixes with optional model (both/bandit/demucs/
        auto/adaptive), environment (default true), bed without source and bed_start.
        Separate returns paths, accepts up to four ranges=[[start,end]]. Auto tries BandIt then Demucs for voice,
        adaptive also on possible gaps. Listen to selected_stem and check environment_available.
        Revise dialogue with explicit lines then check_cut again. Voice-over: voices, narrate.
        """
        if action == "separate":
            return await _separate(jobs, actions, options)
        if action != "compare":
            return await actions.call("prepare_audio", action, options)
        from clipflow.editing.review.compact_candidates import SourceComparison, compare_source

        request = SourceComparison.model_validate(options)
        report = await anyio.to_thread.run_sync(compare_source, jobs.workspace, request)
        return await _listening_copies(actions, report)

    @server.tool(structured_output=False, annotations=ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, openWorldHint=True))
    async def search_online(action: str, options: dict):
        """Search online only when the user asks. Send descriptions, never paths or secrets.

        Sounds: provider, openverse. Video: search_provider, inspect_provider, import_provider.
        compare_enhancement with download=true fetches missing weights.
        fish_status checks Fish account access without synthesis.
        Paid voice-over: narrate, elevenlabs_voices.
        """
        from clipflow.setup import api_keys

        await anyio.to_thread.run_sync(api_keys.refresh)
        return await actions.call("search_online", action, options)

    @server.tool(structured_output=False, annotations=local)
    async def design_sound(options: dict, action: str = "search", task_scope: TaskScope | None = None):
        """Search local SFX with English query, folders and limit (1 to 10). Check partial results before deciding.

        Compare uses base, start, end, at and either paths (1–2 sounds, auto-fit and layer) or variants.
        Use source(path) to copy an editable sound. See docs/custom-sfx.md for clipflow.sdk.render_sfx_draft.
        Publish a draft path with check_only for duplicates or personal=true on request.
        Index status uses the last search folders by default. Use action=start inside options to start.
        Also browse, synthesize (impact duration up to 1 s), save, recipes and apply.
        """
        nonlocal last_sound_folders
        if action == "index":
            options = dict(options)
            rename_option(options, "op", "action")
            if not options:
                options["action"] = "status"
            if options.get("action") == "status" and last_sound_folders:
                options.setdefault("folders", last_sound_folders)
        if action == "overlay" and not options.get("dry_run"):
            return await render("design_sound", action, options, task_scope)
        result = await actions.call("design_sound", action, options)
        if action == "search":
            last_sound_folders = options.get("folders")
        if action == "compare":
            report = result if isinstance(result, dict) else json.loads(result[0].text)
            report["note"] = "Listen to each attached take. Use review_edit action listen to replay a preview."
            return await _listening_copies(actions, report)
        return result

    @server.tool(structured_output=False, annotations=local)
    async def mix_audio(options: dict, action: str = "render", task_scope: TaskScope | None = None):
        """Use from_cut with plan or plans from preview_edit, then render with the returned audio plan.

        Render options: plan (object or audio.json path), optional video and replacement_reason.
        Inspect or revise with inspect, gain, effect and apply. Place inserts a prepare_audio take
        using path, expected_version, take (audio_lock), at and optional prefix. Render the new path.
        Keep the rendered audio_lock for export_edit.
        """
        if action == "place":
            from clipflow.editing.review.compact_candidates import PlaceTake, place_take

            return await anyio.to_thread.run_sync(place_take, jobs.workspace, PlaceTake.model_validate(options))
        if action == "render" and isinstance(options.get("plan"), str):
            from clipflow.sound.mix_revision import inspect_audio_plan

            snapshot = await anyio.to_thread.run_sync(inspect_audio_plan, jobs.workspace, options["plan"], True)
            options = dict(options, plan=snapshot["plan"])
        if action == "render" and options.get("video"):
            return compact_report(await render("mix_audio", action, options, task_scope))
        result = await actions.call("mix_audio", action, options)
        return compact_report(result) if action == "render" else result
