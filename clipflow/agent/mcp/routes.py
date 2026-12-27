"""Route the actions of each tool to checked local operations."""

from contextlib import asynccontextmanager

from mcp.server.fastmcp.exceptions import ToolError

from clipflow.agent.mcp.replies import agent_names


def tool_meta(category: str, related: list[str], *examples: dict) -> dict:
    """Keep the offline catalog links and examples alongside each operation."""
    meta: dict[str, object] = {"clipflow/category": category, "clipflow/related": related}
    if examples:
        meta["clipflow/examples"] = list(examples)
    return meta


class OperationRegistry:
    """Expose only handlers addressed by the routes."""

    def __init__(self, names, live):
        from mcp.server.fastmcp.tools import ToolManager

        self.manager = ToolManager()
        self.names = names
        self.pending = {}
        self.live = live
        self.get_context = None

    def tool(self, **settings):
        """Keep reachable handlers. Their input and result contracts compile on first use."""
        def register(fn):
            name = settings.get("name", fn.__name__)
            if name in self.names:
                self.pending[name] = fn, settings
            return fn

        return register

    def get(self, name):
        if name in self.pending:
            fn, settings = self.pending[name]
            self.manager.add_tool(fn, **settings)
            self.pending.pop(name, None)
        return self.manager.get_tool(name)

    async def call(self, name, arguments):
        """Forward the active request context for approvals and progress."""
        self.get(name)
        context = self.get_context() if self.get_context else None
        return await self.manager.call_tool(name, arguments, context=context, convert_result=True)

    def close(self):
        self.live.close()


def register_operations(server, jobs, live):
    """Bind every operation to a registry sharing the caller's graphics session."""
    from mcp.types import ToolAnnotations

    from clipflow.agent.mcp.actions.animation import register_animation
    from clipflow.agent.mcp.actions.graphics import register_graphics
    from clipflow.agent.mcp.actions.layers import register_layers
    from clipflow.agent.mcp.actions.masks import register_masks
    from clipflow.agent.mcp.actions.mix import register_mix
    from clipflow.agent.mcp.actions.picture import register_picture
    from clipflow.agent.mcp.actions.project import register_project
    from clipflow.agent.mcp.actions.sounds import register_sounds

    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
    for register in (register_sounds, register_mix, register_layers, register_picture, register_project,
                     register_masks, register_animation):
        register(server, jobs, read, write)
    register_graphics(server, jobs, live, read, write)


def create_operations(jobs, names):
    """Bind the named operations to one workspace."""
    from clipflow.agent.mcp.actions.vfx import register_vfx
    from clipflow.picture.blender.session import LiveSession

    live = LiveSession(getattr(jobs, "workspace", None))
    registry = OperationRegistry(names, live)
    register_operations(registry, jobs, live)
    register_vfx(registry, jobs)
    missing = names.difference(registry.pending)
    if missing:
        raise RuntimeError(f"Missing ClipFlow operations: {sorted(missing)}")
    return registry


# Only these operations can be addressed by an action name.
ACTIONS = {
    "inspect_scene": {"lines": "find_lines", "streams": "select_source_audio",
                      "reel": "review_reel"},
    "inspect_music": {"cues": "music_cues"},
    "design_graphics": {
        "render": "render_graphics", "preview": "preview_graphics", "inspect": "inspect_graphics_source",
        "revise": "rerender_graphics", "open": "open_blender_session", "step": "blender_session_step",
        "close": "close_blender_session", "scene": "inspect_blender_scene", "edit": "edit_blender_scene",
        "catalog": "animation_catalog",
        "recipe": "animation_recipe", "animate": "create_animation",
        "animation": "inspect_animation", "check": "check_animation", "change": "revise_animation",
        "sample": "preview_animation", "compare": "review_animation", "encode": "render_animation",
    },
    "compose_layers": {
        "enhancement_models": "list_enhancement_models", "compare_enhancement": "compare_enhancement",
        "save_graphics": "save_graphics", "overlay_source": "overlay_source",
        "index_assets": "index_assets", "catalog": "visual_catalog", "audition": "audition_visual",
        "add": "add_overlay", "adjust": "add_adjustment", "stack": "composite_layers",
        "preview": "preview_composition", "inspect": "inspect_composition", "render": "render_composition",
        "update": "update_layer", "replace": "replace_layer_source", "animate": "animate_cut",
        "color": "analyze_color", "grade": "preview_grade", "flatten": "precompose",
        "masks": "list_masks", "mask": "inspect_mask", "sequence": "inspect_mask_sequence",
        "key": "key_mask", "segment": "segment_mask", "refine": "refine_mask", "combine": "combine_masks",
        "correct": "correct_mask", "activate": "activate_mask", "preset": "apply_effect_preset",
        "save_preset": "save_effect_preset", "program": "save_effect_program", "recipes": "list_visual_recipes",
        "recipe": "visual_recipe", "save_recipe": "save_visual_recipe", "overlays": "search_overlays",
        "overlay": "inspect_overlay", "import": "import_overlay",
    },
    "design_sound": {
        "publish": "publish_custom_sfx", "source": "checkout_custom_sfx",
        "search": "rank_sfx", "browse": "search_sfx", "index": "index_sfx", "compare": "audition_sfx",
        "recipes": "list_sfx_recipes", "recipe": "inspect_sfx_recipe", "save": "save_sfx_recipe",
        "apply": "apply_sfx_recipe", "synthesize": "synthesize_sfx", "providers": "list_sfx_providers",
        "overlay": "mix_sfx",
    },
    "mix_audio": {
        "render": "mix_audio", "from_cut": "cut_audio_plan", "inspect": "inspect_audio_plan",
        "gain": "revise_audio_gain", "effect": "revise_audio_effect", "effects": "audio_effect_catalog",
        "save_dsp": "save_audio_dsp", "dsp": "inspect_audio_dsp",
        "process": "apply_audio_dsp",
    },
    "export_edit": {
        "enhance": "enhance_video",
        "timeline": "render_composition",
        "project": "render_project",
    },
    "review_edit": {"listen": "listen_audio", "measure": "inspect_audio", "frames": "inspect_frames"},
    "prepare_audio": {"separate": "separate_audio", "align": "align_dialogue", "revise": "revise_dialogue",
                      "voices": "narration_capabilities", "narrate": "narrate_local"},
    "explore_motion": {"inspect": "shot_cues", "render": "render_time_map"},
    "search_online": {
        "provider": "search_provider_sfx", "openverse": "search_openverse_sfx",
        "search_provider": "search_provider_overlays", "inspect_provider": "inspect_provider_overlay",
        "import_provider": "import_provider_overlay", "compare_enhancement": "compare_enhancement",
        "narrate": "narrate", "elevenlabs_voices": "list_elevenlabs_voices", "fish_status": "fish_status",
    },
}


def require_local(options):
    """Keep network access in search_online, since clients approve a tool as a whole.

    Local searches and renders waited 23 minutes for reviews meant for online actions.
    """
    enhancement = options.get("enhancement")
    if options.get("download") or isinstance(enhancement, dict) and enhancement.get("download"):
        raise ValueError("Fetch missing weights with search_online(action='compare_enhancement', options with "
                         "download=true), then repeat this call without download.")
    if options.get("provider") not in (None, "local") or str(options.get("asset_id") or "").startswith("pixabay:"):
        raise ValueError("Use search_online for providers: search_provider, inspect_provider or import_provider.")


class RoutedActions:
    """Own a private registry for this editing session."""

    def __init__(self, jobs):
        names = {name for group in ACTIONS.values() for name in group.values()}
        self.operations = create_operations(jobs, names)

    @asynccontextmanager
    async def lifespan(self, server):
        """Close any interactive Blender session on transport shutdown."""
        try:
            yield {}
        finally:
            self.operations.close()

    async def describe(self, group, action=None):
        """List actions by default and expand one input schema on request."""
        if group not in ACTIONS:
            raise ValueError(f"Available action groups: {', '.join(ACTIONS)}")
        custom = {"prepare_audio": "compare", "explore_motion": "compare", "mix_audio": "place"}
        if action is None:
            names = list(ACTIONS[group])
            if group in custom:
                names.append(custom[group])
            return {"group": group, "actions": names}
        if custom.get(group) == action:
            from clipflow.editing.review.compact_candidates import (
                MotionComparison,
                PlaceTake,
                SourceComparison,
            )

            model = {"prepare_audio": SourceComparison, "explore_motion": MotionComparison, "mix_audio": PlaceTake}[group]
            return dict(group=group, action=action, options=model.model_json_schema())
        if action not in ACTIONS[group]:
            raise ValueError(f"Choose a {group} action: {', '.join(ACTIONS[group])}")
        tool = self.operations.get(ACTIONS[group][action])
        return dict(group=group, action=action, description=tool.description, options=tool.parameters)

    async def call(self, group, action, options):
        """Reject unknown arguments before forwarding through the original MCP validation."""
        if action not in ACTIONS[group]:
            raise ValueError(f"Unknown {group} action. Use project_context(guide_for='{group}').")
        name = ACTIONS[group][action]
        schema = self.operations.get(name).parameters
        unknown = options.keys() - schema.get("properties", {}).keys()
        missing = set(schema.get("required", ())) - options.keys()
        if unknown or missing:
            raise ValueError(f"{group}.{action}: missing {sorted(missing)}, unknown {sorted(unknown)}. "
                             "Use project_context(guide_for=..., action=...) for fields.")
        if group != "search_online":
            require_local(options)
        try:
            result = await self.operations.call(name, options)
        except ToolError as error:
            # The shared operations name tools this server does not offer.
            raise ToolError(agent_names(str(error))) from error
        if isinstance(result, tuple):
            return result[1]
        return result
