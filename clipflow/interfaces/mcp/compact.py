"""Expose focused ClipFlow workflows over MCP."""

import json
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictInt

from clipflow.application.editing.personal_effects import Publication
from clipflow.application.mcp import edit_workflow, review_memory
from clipflow.application.mcp.project_effects import EffectsAt, ExtractRecipe, project_effects
from clipflow.interfaces.mcp.compact_instructions import SERVER_INSTRUCTIONS
from clipflow.interfaces.mcp.compact_routes import ACTIONS, CompactActions, guide
from clipflow.interfaces.mcp.render_review import RenderReview, TaskScope
from clipflow.interfaces.mcp.tools import with_sheets

_EFFECT_ACTIONS = {"effects_at": EffectsAt, "extract_recipe": ExtractRecipe}


def _rename(options, old, new):
    """Normalize an alternate field without discarding conflicting values."""
    if old in options:
        if new in options:
            raise ValueError(f"Supply only one of {old} and {new}.")
        options[new] = options.pop(old)


def _review_windows(action, options):
    """Keep file times absolute and limit each listening copy to five seconds."""
    args = dict(options)
    if action == "frames":
        _rename(args, "path", "video")
        _rename(args, "seconds", "timestamps")
        return [args]
    if "start" not in args or not {"end", "duration"}.intersection(args):
        return [args]
    start = float(args["start"])
    if "duration" in args:
        if "end" in args:
            raise ValueError("Supply end or duration, not both.")
        args["end"] = start + float(args.pop("duration"))
    end = float(args["end"])
    if not (math.isfinite(end) and 0 <= start < end and end - start <= 15):
        raise ValueError("Choose a positive audio window of at most 15 seconds.")
    count = math.ceil((end - start) / 5)
    edges = [start + (end - start) * i / count for i in range(count)] + [end]
    return [dict(args, start=a, end=b) for a, b in zip(edges, edges[1:])]


class TrialTiming(BaseModel):
    """Optional placement controls for one trial on the original song clock."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    lines: list[dict] | None = None
    trims: list[list[float] | None] | None = None
    holds: list[float | None] | None = None
    own_lines: bool = False
    events: list[dict] | None = None
    speeds: list[float | None] | None = None
    include_words: bool = False
    auto_shift: bool = False
    cut_times: list[float | None] | None = None
    ramps: list[dict] | None = None
    retiming: list[dict] | None = None


def create_compact_server(jobs):
    """Bind compact operations to the workspace's existing job manager."""
    import anyio
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    from clipflow.interfaces.mcp.live_events import observe

    workspace = getattr(jobs, "workspace", None)

    class LiveServer(FastMCP):
        async def call_tool(self, name, arguments):
            return await observe(workspace, super().call_tool, name, arguments)

    actions = CompactActions(jobs)
    last_sound_folders = None
    server = LiveServer("ClipFlow", lifespan=actions.lifespan, instructions=SERVER_INSTRUCTIONS)

    actions.operations.get_context = server.get_context
    reviews = RenderReview(server)

    async def render(group, action, options, task_scope):
        turn = reviews.capture()
        result = await actions.call(group, action, options)
        return await reviews.attach(jobs, turn, task_scope, f"{group}.{action}", result)

    @server.tool(structured_output=False)
    async def inspect_scene(
        video: str, start: float | None = None, end: float | None = None,
        include_frames: bool = True, shot: str | None = None,
        action: Literal["view", "lines", "streams", "speakers", "reel"] = "view", options: dict | None = None,
    ):
        """Give start and end in source seconds for an overview, or a shot ID for detail.

        First use prepares shots and transcription for the whole source. Repeat while state is
        preparing. Use shot with frames before plan_cut to inspect movement, repeats and lines.
        Only overviews support include_frames=false. For lines, streams and speakers give video
        and extra fields in options. Reel takes video and ordered ranges. No playback is implied.
        """
        if action != "view":
            if shot is not None or not include_frames or start is not None or end is not None:
                raise ValueError("Give video and options alone for this action")
            if options and "video" in options:
                raise ValueError("Give video once at the top level")
            if action == "reel":
                values = dict(options or {})
                ranges = values.get("ranges", [])
                if not isinstance(ranges, list) or any(not isinstance(item, dict) or
                                                       item.get("video", video) != video for item in ranges):
                    raise ValueError("Use ranges from the selected video")
                values["ranges"] = [dict(item, video=video) for item in ranges]
                return await actions.call("inspect_scene", action, values)
            return await actions.call("inspect_scene", action, dict(options or {}, video=video))
        if options is not None:
            raise ValueError("View uses direct arguments")
        if shot is not None:
            if not shot.strip() or start is not None or end is not None or not include_frames:
                raise ValueError("Give a nonempty shot ID alone with frames enabled")
        elif start is None or end is None or not end > start:
            raise ValueError("end must be after start")
        state = await anyio.to_thread.run_sync(jobs.prepare_source, video)
        if state["state"] != "done":
            return state
        if shot is not None:
            result = await anyio.to_thread.run_sync(
                lambda: jobs.look_shot(video, shot=shot, inspect_motion=True, inspect_repeats=True)
            )
            return with_sheets(guide(result), "shot")
        result = await anyio.to_thread.run_sync(
            lambda: jobs.look_source(video, start, end, include_frames=include_frames)
        )
        return with_sheets(result, "look")

    @server.tool()
    async def project_context(guide_for: str | None = None, action: str | None = None) -> dict:
        """Report capabilities. For a short VFX example use guide_for='compose_layers'. Add action for full schema."""
        from clipflow.application.mcp.capabilities import get_capabilities

        if guide_for is not None:
            if guide_for == "compose_layers" and action in _EFFECT_ACTIONS:
                return dict(group=guide_for, action=action, options=_EFFECT_ACTIONS[action].model_json_schema())
            if guide_for == "compose_layers" and action == "publish_recipe":
                return dict(group=guide_for, action=action, options=Publication.model_json_schema())
            if guide_for == "review_edit" and action == "workflow":
                return dict(group=guide_for, action=action, options=edit_workflow.workflow_schema())
            if guide_for == "review_edit" and action in review_memory.ACTIONS:
                return dict(group=guide_for, action=action,
                            options=review_memory.ACTIONS[action].model_json_schema())
            if guide_for == "plan_cut" and action in (None, "timing"):
                return {"group": guide_for, "actions": ["timing"], "timing": TrialTiming.model_json_schema()}
            result = await actions.describe(guide_for, action)
            if guide_for == "design_sound" and action == "index":
                result["description"] += " Empty options check status for the last search. With folders alone, start."
            if guide_for == "review_edit" and action == "listen":
                result["description"] = (
                    "Listen from start to end in file seconds, up to 15 seconds in ordered WAV parts "
                    "of at most five seconds. Use duration instead of end for a relative length."
                )
            if guide_for == "compose_layers" and action is None:
                result["actions"].extend([*_EFFECT_ACTIONS, "publish_recipe"])
            if guide_for == "compose_layers" and action == "save_recipe":
                result["example"] = dict(name="Light pass", fps=30, frames=12, recipe={
                    "mode": "over", "wipe": {"kind": "linear_wipe"},
                    "post": {"effects": [{"kind": "bloom", "params": {"intensity": 0.4}}]},
                })
                result["next"] = (
                    "Expand with recipe_id, frames and after_clip. Check required_at_cut against real handles. "
                    "Keep name, fps and frames outside recipe. Bloom intensity is 0 to 1. "
                    "Use the returned ID. Audition close duplicate_check matches before publishing."
                )
            if guide_for == "review_edit" and action in ("frames", "listen"):
                schema = result["options"]
                if action == "listen":
                    schema = dict(schema, required=["path", "start"], oneOf=[
                        {"required": ["end"]}, {"required": ["duration"]},
                    ], properties={**schema["properties"], "duration": {"type": "number", "exclusiveMinimum": 0, "maximum": 15}})
                result["options"] = {**schema, "properties": {**schema["properties"], "run": {
                    "type": "string", "pattern": "^[0-9a-f]{32}$",
                    "description": "Workflow key when the current connection has no unique turn binding.",
                }}}
            if guide_for == "review_edit" and action is None:
                result["actions"].extend(review_memory.ACTIONS)
                result["actions"].append("workflow")
                result["example"] = {"action": "compare", "options": {
                    "baseline": "draft.mp4", "candidate": "revision.mp4", "focus": "sword catch",
                    "intent": "Keep the hand readable through contact", "timestamps": [2.9, 3.0, 3.1],
                }}
            if guide_for == "compose_layers" and action is None:
                result["vfx"] = {
                    "discover": {"action": "catalog", "options": {"intent": "follow fast motion"}},
                    "compare": {"action": "audition", "options": {
                        "video": "cut.mp4", "start_frame": 24, "duration_frames": 12,
                        "cut_frame": 30, "candidates": ["recipe:impact", "echo"]}},
                    "example": {
                        "action": "adjust",
                        "options": {
                            "video": "cut.mp4", "layer_id": "contact", "start_frame": 30, "duration_frames": 6,
                            "effects": {"effects": [{"kind": "camera_shake", "amplitude": 0.012, "decay": 3.0}]},
                        },
                    },
                    "alternatives": [
                        {"kind": "directional_blur", "angle_deg": 0, "length": 0.01},
                        {"kind": "bloom", "params": {"threshold": 0.6, "intensity": 0.35}, "mix": 0.5},
                    ],
                    "next": "Fit the range to the cue. For revisions replace video with composition. "
                            "Preview the range, export_edit.timeline with the latest composition and check frames.",
                    "python": "Build clipflow.contracts.effect_stack.EffectStack once. Call "
                              "clipflow.rendering.stack_cpu.render_stack(rgba, stack, frame, frame_count=count) "
                              "with premultiplied float32 RGBA and a zero-based local frame.",
                }
            return result
        if action is not None:
            raise ValueError("action requires guide_for")
        info = await anyio.to_thread.run_sync(get_capabilities, jobs.workspace, False)
        names = ("whisper", "demucs", "bandit", "clap", "interpolation", "blender", "hyperframes")
        features = {k: dict(info["features"][k]) for k in names}
        for engine in ("blender", "hyperframes"):
            feature = features[engine]
            if "operations" in feature:
                feature["actions"] = [k for k, v in ACTIONS["design_graphics"].items() if v in feature["operations"]]
                feature["tool"] = "design_graphics"
                del feature["operations"]
                feature.pop("operation", None)
        return {
            "features": features,
            "executables": info["executables"],
            "shared_sfx": info["shared_sfx_folder"],
            "vfx": "Discover VFX, assets and overlays with compose_layers.catalog, compare via audition, apply timed stacks via adjust.",
            "inference_tested": False,
        }

    @server.tool()
    async def inspect_music(
        audio: str, start: float | None = None, end: float | None = None,
        action: Literal["structure", "cues"] = "structure", options: dict | None = None,
    ):
        """Inspect song structure or detailed timing within 30 seconds. For cues add bounds and optional view."""
        if action == "cues":
            if start is None or end is None or (options and options.keys() & {"audio", "start", "end"}):
                raise ValueError("Give audio, start and end once at the top level")
            reply = await actions.call("inspect_music", action, dict(options or {}, audio=audio, start=start, end=end))
            return reply if isinstance(reply, dict) else json.loads(reply[0].text)
        if options is not None:
            raise ValueError("Only cues accepts options")
        return await anyio.to_thread.run_sync(jobs.look_song, audio, start, end)

    @server.tool(structured_output=False)
    async def plan_cut(
        video: str, audio: str, brief: str, chapters: list[dict], why: str = "",
        trial_chapter: StrictInt | None = None, previous: list[str] | None = None,
        timing: dict | None = None,
    ):
        """Plan an edit from inspected shots and music.

        Call inspect_music first. Each chapter needs music_start, duration, source bounds,
        story and moments with shot, saw and role. Give why for a partial song.
        Set trial_chapter (zero-based) for a trial and pass its plan to check_cut. Use previous
        for earlier trial paths. Optional timing keys include cut_times, events, lines, speeds,
        retiming and own_lines. A moment hit is a hint, cut_times fixes boundaries.
        """
        if trial_chapter is not None and not 0 <= trial_chapter < len(chapters):
            raise ValueError("Invalid chapter index")
        if trial_chapter is None and (previous is not None or timing is not None):
            raise ValueError("previous and timing require trial_chapter")
        options = TrialTiming.model_validate(timing or {}).model_dump(exclude_unset=True)
        story = await anyio.to_thread.run_sync(jobs.plan_song, video, audio, brief, chapters, why)
        if trial_chapter is None or story["status"] != "ok":
            return guide(story)
        chapter = story["chapters"][trial_chapter]
        trial = await anyio.to_thread.run_sync(
            lambda: jobs.try_cut(video, None, None, audio, chapter["music_start"], chapter["duration"],
                                 previous=previous, **options)
        )
        return with_sheets(guide(trial), "cut")

    @server.tool(structured_output=False)
    async def check_cut(plan: str, answer: dict | None = None):
        """Review plan_cut's trial one clip at a time. Omit answer for the first view."""
        result = guide(await anyio.to_thread.run_sync(jobs.check_cut, plan, answer))
        if "sheets" in result:
            return with_sheets(result, "check", "START, MIDDLE and END")
        return result

    async def listening_copies(report):
        from mcp.types import TextContent

        parts = [TextContent(type="text", text=json.dumps(report, ensure_ascii=False))]
        for row in report["takes"]:
            args = dict(path=row["preview"], start=0, end=min(5, report["duration"]))
            parts.append(TextContent(type="text", text=row["name"]))
            parts.extend(await actions.call("review_edit", "listen", args))
        return parts

    @server.tool(structured_output=False)
    async def prepare_audio(
        options: dict, action: Literal["compare", "separate", "align", "revise"] = "compare",
    ):
        """Compare original, BandIt and Demucs for up to 5 s. Options: path, start, end in source seconds.

        Optional environment (default true), model (both/bandit/demucs), bed and bed_start for context.
        Use a bed without the source. Listen before choosing. Separate returns stems only.
        Revise replaces a trial's dialogue with explicit lines and requires a new check_cut.
        """
        if action != "compare":
            return await actions.call("prepare_audio", action, options)
        from clipflow.application.editing.compact_candidates import SourceComparison, compare_source

        request = SourceComparison.model_validate(options)
        report = await anyio.to_thread.run_sync(compare_source, jobs.workspace, request)
        return await listening_copies(report)

    @server.tool(structured_output=False)
    async def design_sound(options: dict, action: str = "search", task_scope: TaskScope | None = None):
        """Search local SFX with English query, folders and limit. Check partial results before deciding.

        Compare uses base, start, end, at and either paths (1–2 sounds, auto-fit and layer) or variants.
        Use source(path) to copy an editable sound. See docs/custom-sfx.md for clipflow.sdk.render_sfx_draft.
        Publish a draft path with check_only for duplicates or personal=true on request.
        Index status uses the last search folders by default. Use action=start inside options to start.
        Also supports browse, synthesize, save, recipes and apply. See project_context for fields.
        """
        nonlocal last_sound_folders
        if action == "index":
            options = dict(options)
            _rename(options, "op", "action")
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
            return await listening_copies(report)
        return result

    @server.tool(structured_output=False)
    async def mix_audio(options: dict, action: str = "render", task_scope: TaskScope | None = None):
        """Use from_cut with plan or plans from preview_edit, then render with the returned audio plan.

        Render options: plan (object or audio.json path), optional video and replacement_reason.
        Inspect or revise with inspect, gain, effect and apply. Place inserts a prepare_audio take
        using path, expected_version, take (audio_lock), at and optional prefix. Render the new path.
        Keep the rendered audio_lock for export_edit.
        """
        if action == "place":
            from clipflow.application.editing.compact_candidates import PlaceTake, place_take

            return await anyio.to_thread.run_sync(place_take, jobs.workspace, PlaceTake.model_validate(options))
        if action == "render" and isinstance(options.get("plan"), str):
            from clipflow.application.editing.audio_revision import inspect_audio_plan

            snapshot = await anyio.to_thread.run_sync(inspect_audio_plan, jobs.workspace, options["plan"], True)
            options = dict(options, plan=snapshot["plan"])
        if action == "render" and options.get("video"):
            return await render("mix_audio", action, options, task_scope)
        return await actions.call("mix_audio", action, options)

    @server.tool(structured_output=False)
    async def explore_motion(options: dict, action: Literal["inspect", "compare", "render"] = "inspect",
                             task_scope: TaskScope | None = None):
        """Inspect video, start, end (source seconds, up to 10 s) for motion and interpolation risks.

        Compare adds audio, optional music_start, speed (default 0.5), interpolation (auto/rife/film/off),
        width, height and fps. Compare one continuous action. Render accepts a custom plan.
        """
        if action == "render":
            return await render("explore_motion", action, options, task_scope)
        if action != "compare":
            return await actions.call("explore_motion", action, options)
        from clipflow.application.editing.compact_candidates import MotionComparison, compare_motion

        request = MotionComparison.model_validate(options)
        return await anyio.to_thread.run_sync(compare_motion, jobs.workspace, request)

    @server.tool(structured_output=False, annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
    async def design_graphics(action: str, options: dict):
        """Create editable graphics. Use catalog for VFX and transitions. Render trusted Blender or HyperFrames scenes.

        Preview samples Blender frames starting at 1. Inspect and revise existing graphics.
        Rendered media must be placed separately. Client approval is required for scene execution.
        """
        return await actions.call("design_graphics", action, options)

    @server.tool(structured_output=False)
    async def compose_layers(action: str, options: dict, task_scope: TaskScope | None = None):
        """Search VFX, assets and overlays together via catalog (intent, optional types list: vfx, asset, overlay).

        To index new visual assets and overlays, use index_assets (op=next), describe sheets and save until done.
        Set layer_id, start_frame (zero-based), duration_frames and effects.effects. Add overlays via add with path.
        Audition with video, start_frame, duration_frames and candidates. The first matching catalog VFX
        can also appear with a suggested layer.
        Python edits can use EditSources.audition with the same arguments and intent. View sheets[0] as JPEG.
        Use EditSources.overlay(path, start_frame, duration_frames, peak_frame=hit) in a with block to
        blend a library file on BGR frames. Overlay timing aligns to the accent or the window center.
        For examples call project_context(guide_for='compose_layers'). Preview and render the latest composition.
        Use enhancement_models and compare_enhancement to test upscaling before export_edit(action='enhance').
        Use effects_at with plan and seconds, then extract_recipe by layer_id or after_clip.
        Use publish_recipe only when asked to keep a personal preset across projects.
        Save rendered Blender or HyperFrames scenes via save_graphics. Use overlay_source to edit a copy.
        """
        if action in _EFFECT_ACTIONS:
            request = _EFFECT_ACTIONS[action].model_validate(options)
            return await anyio.to_thread.run_sync(project_effects, jobs.workspace, request)
        if action == "publish_recipe":
            from clipflow.application.mcp.custom_recipes import publish_visual

            return await anyio.to_thread.run_sync(publish_visual, jobs.workspace, options)
        if (action in ("render", "stack", "encode") and options.get("preview") is None
                and not options.get("transparent")):
            return await render("compose_layers", action, options, task_scope)
        if action in ("catalog", "audition"):
            from clipflow.application.mcp.visual_context import hook_session

            token = hook_session.set(reviews.visual_session())
            try:
                return await actions.call("compose_layers", action, options)
            finally:
                hook_session.reset(token)
        return await actions.call("compose_layers", action, options)

    @server.tool(structured_output=False)
    async def preview_edit(
        plan: str | None = None, plans: list[str] | None = None, source_effects: bool = True,
        keep: list[dict] | None = None, duck_db: float | None = None,
        task_scope: TaskScope | None = None,
    ):
        """Render checked trial plan or ordered plans. Poll unchanged while rendering, then review_edit."""
        turn = reviews.capture()
        result = await anyio.to_thread.run_sync(
            lambda: jobs.apply_cut(plan, source_effects, plans=plans, keep=keep, duck_db=duck_db)
        )
        result = guide(result)
        if "look_final_args" in result:
            result["review_args"] = result.pop("look_final_args")
            result["next"] = "Call review_edit with review_args and check the rendered file with sound."
        return await reviews.attach(jobs, turn, task_scope, "preview_edit", result)

    @server.tool(structured_output=False)
    async def review_edit(
        plan: str | None = None, plans: list[str] | None = None, answer: dict | None = None,
        action: Literal["cut", "listen", "measure", "frames", "compare", "record", "memory", "workflow"] = "cut",
        options: dict | None = None,
    ):
        """Review preview_edit using its original trial paths. Omit answer to see frames and questions.

        For any file use listen (path, start, end or duration, up to 15 s in 5 s parts), measure (up to 30 s), or frames
        (video, timestamps). Before verified, sample the current baseline with frames.
        Include options.run for manual or reconnected workflows. Do not claim unheard audio.
        Compare aligned renders with baseline, candidate, focus, intent and 2-4 timestamps.
        Record comparison, choice (baseline/candidate/tie/retry), observation and next_change for retry.
        Resume with memory (baseline, optional focus). These notes never approve a cut.
        Start workflow on the first full draft with run=turn key, baseline=draft path, max_iterations=2 by default.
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
            if action == "workflow":
                result = await anyio.to_thread.run_sync(edit_workflow.workflow, jobs.workspace, options or {})
                if options.get("op") == "event":
                    reviews.event(options, result)
                return result
            if action in ("frames", "listen"):
                parts = []
                for window in _review_windows(action, options or {}):
                    parts.extend(await reviews.sample(jobs, actions, action, window))
                return parts
            if action in review_memory.ACTIONS:
                result = await anyio.to_thread.run_sync(
                    review_memory.review_iteration, jobs.workspace, action, options or {}
                )
                if action == "compare":
                    return with_sheets(result, "comparison", "1 baseline, 2 candidate, video seconds")
                return result
            return await actions.call("review_edit", action, options or {})
        if options is not None:
            raise ValueError("Use plan or plans for cut review")
        result = guide(await anyio.to_thread.run_sync(lambda: jobs.look_final(plan, plans, answer)))
        return with_sheets(result, "final", "frames of the rendered edit") if "sheets" in result else result

    @server.tool(structured_output=False)
    async def export_edit(options: dict, action: str = "project", task_scope: TaskScope | None = None):
        """Preflight a project with plan (ProjectPlan or project JSON path) and optional audio_lock.

        Repeat with render=true after checking compatibility. For a completed preview_edit use
        cut or cuts instead of plan to carry its picture and scene mix forward. Use timeline
        with composition for a layered file instead. Full renders queue review on hooked turns.
        Use enhance with video and enhancement (model, scale, strength) to upscale a finished copy.
        For a targeted fix only, set task_scope="targeted" on the first full render.
        """
        if action == "project" and ("cut" in options or "cuts" in options):
            if "plan" in options:
                raise ValueError("Give plan or cut/cuts, not both")
            options = dict(options)
            source = await anyio.to_thread.run_sync(
                jobs.cut_audio_plan, options.pop("cut", None), options.pop("cuts", None)
            )
            options["plan"] = {"edit": source["edit"]}
            if not options.get("audio_lock"):
                options["plan"]["audio"] = source["plan"]
            result = await render("export_edit", action, options, task_scope)
            report = result if isinstance(result, dict) else json.loads(result[0].text)
            return dict(report, handoff_warnings=source["warnings"])
        if action in ("project", "timeline", "enhance") and options.get("preview") is None:
            return await render("export_edit", action, options, task_scope)
        return await actions.call("export_edit", action, options)

    return server
