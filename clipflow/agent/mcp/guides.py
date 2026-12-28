"""Answer project_context: which actions exist, which fields they take and what this computer can do."""

from copy import deepcopy
from difflib import get_close_matches
from functools import cache

import anyio
from pydantic import BaseModel

from clipflow.agent import edit_defaults, edit_workflow
from clipflow.agent.mcp.routes import ACTIONS
from clipflow.agent.mcp.tools.sources import TrialTiming
from clipflow.editing.project.project_effects import BatchAdjustment, EffectsAt, ExtractRecipe
from clipflow.editing.review import review_memory
from clipflow.editing.styles import STYLE_ACTIONS
from clipflow.picture.effects.personal import Publication
from clipflow.setup import api_keys

GUIDE_SETS = {
    "@masks": ("compose_layers.segment", "compose_layers.sequence", "compose_layers.mask",
               "compose_layers.refine", "compose_layers.refine.MatteCleanup", "compose_layers.correct",
               "compose_layers.activate"),
    "@audition": ("compose_layers.audition", "compose_layers.segment", "compose_layers.sequence",
                  "explore_motion.compare", "design_sound.compare"),
    "@effects": tuple(f"compose_layers.adjust.{name}" for name in (
        "LayerGrade", "EffectStack", "TransformEffect", "ScalarCurve", "LightEffect",
        "OpacityEffect", "CameraShakeEffect", "ZoomBlurEffect", "ScalarKey",
    )),
    "@motion": ("explore_motion.render", "explore_motion.render.EditPlan",
                "explore_motion.render.TimelineClip", "explore_motion.render.PlanTransition"),
    "@layers": ("compose_layers.add", "compose_layers.adjust", "compose_layers.add.LayerMask",
                "compose_layers.add.LayerMatte", "compose_layers.adjust.EffectStack"),
    "@picture": ("export_edit.project", "export_edit.project.ProjectPlan",
                 "export_edit.project.EditPlan", "export_edit.project.TimelineClip"),
    "@audio": ("mix_audio.render", "mix_audio.render.AudioTimeline", "mix_audio.render.AudioTrack",
               "mix_audio.render.AudioEvent", "mix_audio.render.GainPoint"),
}


def expand_guides(names):
    """Resolve common lookup chains and deduplicate before generating schemas."""
    expanded = dict.fromkeys(item for name in names for item in GUIDE_SETS.get(name, (name,)))
    if len(expanded) > 16:
        raise ValueError("Choose at most 16 distinct guides after expanding sets")
    return list(expanded)


def field_guide(report, definition=None):
    """Describe one schema level without copying nested definitions into the conversation."""
    schema = report["timing"] if report.get("group") == "plan_cut" else report["options"]
    if definition:
        definitions = schema.get("$defs", {})
        if definition not in definitions:
            matches = get_close_matches(definition, definitions, cutoff=0.35)
            raise ValueError(f"Unknown definition {definition}. Nearby definitions: {matches}")
        schema = definitions[definition]

    def describe(field):
        if "$ref" in field:
            return field["$ref"].rsplit("/", 1)[-1]
        if "enum" in field:
            return field["enum"]
        if "const" in field:
            return {"const": field["const"]}
        for union in ("anyOf", "oneOf"):
            if union in field:
                return [describe(item) for item in field[union]]
        if "items" in field:
            return {"list": describe(field["items"])}
        return field.get("type", "any")

    fields = schema.get("properties", {})
    if not fields:
        return {"choices": describe(schema)}
    limits = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
              "minItems", "maxItems", "minLength", "maxLength"}
    bounds = {name: {k: v for k, v in spec.items() if k in limits}
              for name, spec in fields.items() if limits.intersection(spec)}
    # A free-form object names no fields of its own, so its description is the only place to learn them.
    formats = {name: spec["description"] for name, spec in fields.items()
               if "description" in spec and {"list": "object"} in (kind := describe(spec), *(
                   kind if isinstance(kind, list) else ()))}
    return {
        "required": schema.get("required", []),
        "fields": {name: describe(spec) for name, spec in fields.items()},
        "defaults": {name: spec["default"] for name, spec in fields.items() if spec.get("default") is not None},
        **({"bounds": bounds} if bounds else {}),
        **({"formats": formats} if formats else {}),
    }


async def context_report(jobs, actions, guide_for, action, guides, *, scoped=False, server=None):
    """Return field guides for several actions, or one action's full schema."""
    async def describe(group, operation):
        if group == "inspect_scene" and operation == "view" and server is not None:
            tool = next(tool for tool in await server.list_tools() if tool.name == group)
            schema = tool.inputSchema
            fields = {k: v for k, v in schema["properties"].items() if k not in ("action", "options")}
            return dict(group=group, action=operation, options={**schema, "properties": fields},
                        note="Pass these directly beside action. Use start/end or shots.")
        if scoped and group == "inspect_media":
            from clipflow.agent.mcp.tools.scoped_inspection import Frames, Measure, Window

            model = {"frames": Frames, "measure": Measure, "listen": Window}.get(operation)
            if model:
                return dict(group=group, action=operation, options=model.model_json_schema(),
                            note="Single window. Pass path beside action. Use file seconds.")
        return await describe_context(jobs, actions, group, operation)

    if guides is not None:
        if guide_for is not None or action is not None:
            raise ValueError("Use guides alone")
        guides = expand_guides(guides)
        result = {}
        reports = {}
        for name in guides:
            parts = ("plan_cut.timing" if name in ("plan_cut", "plan_cut.plan") else name).split(".")
            key = tuple(parts[:2])
            try:
                if len(parts) not in (2, 3) or not all(parts):
                    raise ValueError("Expected tool.action or tool.action.Definition")
                if key not in reports:
                    reports[key] = await describe(*key)
                definition = parts[2] if len(parts) == 3 else None
                aliases = {"Bloom": "LightEffect", "Transform": "TransformEffect", "Opacity": "OpacityEffect"}
                resolved = aliases.get(definition, definition) if key == ("export_edit", "project") else definition
                result[name] = field_guide(reports[key], resolved)
                if resolved != definition:
                    result[name]["definition"] = resolved
                if key[0] == "inspect_media" or key == ("inspect_scene", "view"):
                    result[name]["note"] = reports[key]["note"]
            except ValueError as error:
                if len(guides) == 1:
                    raise
                result[name] = {"error": str(error)}
        return {"guides": result, "note": "Field index only. Use guide_for and action for full constraints."}
    return await describe(guide_for, action)


EFFECT_ACTIONS: dict[str, type[BaseModel]] = {"effects_at": EffectsAt, "extract_recipe": ExtractRecipe}


def _own_models(group):
    """Return option models of the actions a tool handles without a routed operation."""
    if group == "inspect_scene":
        from clipflow.editing.project.iteration import Prepare

        return {"prepare": Prepare}
    if group == "export_edit":
        from clipflow.editing.project.iteration import Changes, Delivery

        return {"changes": Changes, "deliver": Delivery}
    if group == "review_edit":
        from clipflow.editing.project.iteration import Sync, Timeline

        return {"sync": Sync, "timeline": Timeline, **review_memory.ACTIONS}
    if group == "compose_layers":
        from clipflow.picture.effects.pixel_lab import PixelCheck

        return {**EFFECT_ACTIONS, "pixel_code": PixelCheck, "publish_recipe": Publication,
                **{name: model for name, (model, _) in STYLE_ACTIONS.items()}}
    return {}


async def describe_context(jobs, actions, guide_for, action):
    """Describe one action, one tool's actions, or this computer's features when no tool is named."""
    if guide_for is not None:
        result = await _own_guide(jobs, guide_for, action)
        if result is None:
            result = _complete_guide(await actions.describe(guide_for, action), guide_for, action)
        if guide_for == "export_edit" and action in ("project", "timeline", "changes", "enhance"):
            from clipflow.agent.mcp.tools.delivery import Check

            result["options"] = _with_properties(result["options"], check=Check.model_json_schema())
        if guide_for == "compose_layers" and action in ("segment", "refine", "correct"):
            sheet = dict(type="boolean", default=False, description="Show the saved mask or compare with its source.")
            result["options"] = _with_properties(result["options"], sheet=sheet)
        return result
    from clipflow.agent.capabilities import get_capabilities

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
        "services": await anyio.to_thread.run_sync(api_keys.refresh),
        "features": features,
        "executables": info["executables"],
        "shared_sfx": info["shared_sfx_folder"],
        **({"user_defaults": dict(chosen, note="The user's Settings. Omit these fields to use them. "
                                               "The brief wins.")}
           if (chosen := edit_defaults.summary()) else {}),
        **({"warning": jobs.warning} if isinstance(getattr(jobs, "warning", None), str) and jobs.warning else {}),
        "vfx": "Discover VFX, assets and overlays with compose_layers.catalog, compare via audition, apply timed stacks via adjust.",
        "inference_tested": False,
    }


def _render_docs(action: str | None) -> dict:
    """Read only published rendering guides from the MCP installation."""
    from clipflow.setup.project_skills import PERFORMANCE, bundled_file

    topics = ("performance", "python-rendering", "effect-performance")
    if action is None:
        return dict(actions=topics, usage="Use project_context(guide_for='docs', action='<topic>').")
    if action not in topics:
        raise ValueError(f"Unknown rendering guide. Choose from {', '.join(topics)}.")
    path = bundled_file(PERFORMANCE)
    if action != "performance":
        path = path.parent / "references" / f"{action}.md"
    return dict(topic=action, markdown=path.read_text(encoding="utf8"))


async def _own_guide(jobs, group, action):
    """Return the guide of an action without a routed operation, else `None`."""
    if group == "docs":
        return await anyio.to_thread.run_sync(_render_docs, action)
    if group == "services" and action is None:
        return dict(services=await anyio.to_thread.run_sync(api_keys.refresh),
                    note="Local check only. not_visible may mean another Windows profile or sandbox. "
                         "unavailable means a read failed. Use search_online.fish_status to test Fish access.")
    if group == "health" and action is None:
        from clipflow.agent.capabilities import health_report

        return await anyio.to_thread.run_sync(health_report, jobs.workspace, getattr(jobs, "warning", None))
    if group == "python" and action is None:
        import sys

        return {"interpreter": sys.executable, "module": "clipflow.sdk", "scope": "MCP host"}
    if group == "plan_cut" and action in (None, "timing"):
        return {"group": group, "actions": ["timing"], "timing": TrialTiming.model_json_schema()}
    if group == "review_edit" and action == "workflow":
        return dict(group=group, action=action, options=edit_workflow.workflow_schema())
    # Routed actions already have a schema. Loading unrelated models can import the renderer.
    if action is None or action in ACTIONS.get(group, {}):
        return None
    model = _own_models(group).get(action)
    if model is None:
        return None
    result = dict(group=group, action=action, options=model.model_json_schema())
    if action == "pixel_code":
        from clipflow.picture.effects.pixel_lab import guide

        result.update(guide())
    return result


def _with_properties(schema, **properties):
    return {**schema, "properties": {**schema["properties"], **properties}}


def _separate_options(schema):
    model = schema["properties"]["model"]
    return _with_properties(schema, model=dict(model, enum=[*model["enum"], "auto", "adaptive"]))


@cache
def _batch_schema():
    """Build the fixed batch contract once, independently of the current project."""
    return BatchAdjustment.model_json_schema()


def _adjust_options(schema):
    batch = deepcopy(_batch_schema())
    definitions = {**schema.get("$defs", {}), **batch.pop("$defs")}
    normal = {key: value for key, value in schema.items() if key != "$defs"}
    return {"$defs": definitions, "type": "object", "required": ["layer_id"], "oneOf": [normal, batch],
            "properties": {**normal["properties"], **batch["properties"]}}


def _project_options(schema):
    definitions = schema["$defs"]
    clip = {name: spec for name, spec in definitions["TimelineClip"]["properties"].items()
            if name not in ("asset_path", "timeline_start", "timeline_end")}
    return _with_properties(
        schema,
        save_plan={"type": "boolean", "description": "Save a validated inline preflight as project JSON."},
        adjustments=dict(definitions["ProjectPlan"]["properties"]["adjustments"],
                         description="Replace all adjustments on a saved project path."),
        clip_updates={
            "type": "array", "minItems": 1,
            "description": "For a saved project path, replace clip fields at fixed timeline positions.",
            "items": {
                "type": "object", "required": ["index"], "minProperties": 2,
                "additionalProperties": False,
                "properties": {"index": {"type": "integer", "minimum": 0}, **clip},
            },
        },
    )


def _review_run(schema):
    return _with_properties(schema, run={
        "type": "string", "pattern": "^[0-9a-f]{32}$",
        "description": "Workflow key when the current connection has no unique turn binding.",
    })


def _listen_options(schema):
    schema = dict(schema, required=["path"], oneOf=[
        {"required": ["start", "end"], "not": {"required": ["ranges"]}},
        {"required": ["start", "duration"], "not": {"required": ["ranges"]}},
        {"required": ["ranges"], "not": {"anyOf": [{"required": [key]} for key in ("start", "end", "duration")]}},
    ])
    return _review_run(_with_properties(
        schema,
        duration={"type": "number", "exclusiveMinimum": 0, "maximum": 15},
        ranges={"type": "array", "minItems": 1, "maxItems": 3, "items": {
            "type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number", "minimum": 0},
        }},
    ))


# Fields a tool adds on top of the operation behind it.
_EXTENDED_OPTIONS = {
    ("compose_layers", "adjust"): _adjust_options,
    ("prepare_audio", "separate"): _separate_options,
    ("export_edit", "project"): _project_options,
    ("review_edit", "frames"): _review_run,
    ("review_edit", "listen"): _listen_options,
}

# Notes and examples shown with a guide. Keys are a tool and its action, or no action for the tool as a whole.
_NOTES: dict = {
    ("review_edit", "listen"): dict(description=(
        "Listen from start to end in file seconds, up to 15 seconds in ordered WAV parts "
        "of at most five seconds. Use duration instead of end for a relative length."
    )),
    ("compose_layers", "save_recipe"): dict(
        example=dict(name="Light pass", fps=30, frames=12, recipe={
            "mode": "over", "wipe": {"kind": "linear_wipe"},
            "post": {"effects": [{"kind": "bloom", "params": {"intensity": 0.4}}]},
        }),
        next=(
            "Expand with recipe_id, frames and after_clip. Check required_at_cut against real handles. "
            "Keep name, fps and frames outside recipe. Bloom intensity is 0 to 1. "
            "Use the returned ID. Audition close duplicate_check matches before publishing."
        ),
    ),
    ("review_edit", None): dict(example={"action": "compare", "options": {
        "baseline": "draft.mp4", "candidate": "revision.mp4", "focus": "sword catch",
        "intent": "Keep the hand readable through contact", "timestamps": [2.9, 3.0, 3.1],
    }}),
    ("compose_layers", None): dict(vfx={
        "components": {
            "save": {"action": "save_component", "options": {"preset": {
                "kind": "motion", "name": "Punch", "effects": [{"kind": "transform", "scale": 1.15}]}}},
            "color": {"action": "save_component", "options": {"preset": {
                "kind": "color", "name": "Soft contrast", "contrast": 0.92}}},
            "reuse": "List via components, open via component (ref). Use clip_update for motion, grade with ref "
                     "for color, mix_audio.process with recipe_id for DSP. For speed ramps pass duration, "
                     "source_start and source_end in seconds to component.",
            "style": "In style.md put exact motion:, color: and dsp: refs in backticks. Saving shares them.",
        },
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
        "batch": {"action": "adjust", "options": {
            "plan": "project.json", "layer_id": "flash", "target": "all_cuts",
            "before_frames": 2, "after_frames": 3, "blend_mode": "screen", "opacity": 0.6,
            "effects": {"effects": [{"kind": "python", "id": "python:<revision>", "params": {}}]},
        }},
        "alternatives": [
            {"kind": "directional_blur", "angle_deg": 0, "length": 0.01},
            {"kind": "bloom", "params": {"threshold": 0.6, "intensity": 0.35}, "mix": 0.5},
        ],
        "next": "Fit the range to the cue. For revisions replace video with composition. "
                "Preview the range, export_edit.timeline with the latest composition and check frames.",
        "python": "Build clipflow.core.contracts.effects.effect_stack.EffectStack once. Call "
                  "clipflow.picture.rendering.raster.stack_cpu.render_stack(rgba, stack, frame, frame_count=count) "
                  "with premultiplied float32 RGBA and a zero-based local frame.",
    }),
}


def _complete_guide(result, group, action):
    """Add the actions, fields and examples a tool puts on top of its routed operations."""
    if action is None:
        result["actions"].extend(_own_models(group))
        if group == "review_edit":
            result["actions"].append("workflow")
    if extend := _EXTENDED_OPTIONS.get((group, action)):
        result["options"] = extend(result["options"])
    if (group, action) == ("design_sound", "index"):
        result["description"] += " Empty options check status for the last search. With folders alone, start."
    if (group, action) == ("compose_layers", "grade"):
        result["options"]["properties"]["ref"] = dict(type="string", pattern="^color:[a-f0-9]{64}$",
                                                       description="Load preset defaults before explicit settings.")
    result.update(_NOTES.get((group, action), {}))
    return result
