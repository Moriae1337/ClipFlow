"""Route the actions of each tool to checked local operations."""

from mcp.server.fastmcp.exceptions import ToolError

from clipflow.agent.mcp.replies import agent_names


def _annotations():
    from mcp.types import ToolAnnotations

    read = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    write = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
    return read, write


def register_operations(server, workspace):
    from clipflow.agent.mcp.actions.masks import register_masks
    from clipflow.agent.mcp.actions.narration import register_narration
    from clipflow.agent.mcp.actions.picture import register_picture
    from clipflow.agent.mcp.actions.providers import register_providers
    from clipflow.agent.mcp.actions.sounds import register_sounds

    read, write = _annotations()
    for register in (register_sounds, register_narration, register_providers, register_picture, register_masks):
        register(server, workspace, read, write)


# Only these operations can be addressed by an action name.
ACTIONS = {
    "edit_visuals": {
        "catalog": "visual_catalog", "segment": "segment_mask", "correct": "correct_mask",
        "sequence": "inspect_mask_sequence", "render": "render_time_map",
        "compare_enhancement": "compare_enhancement", "enhance": "enhance_video",
    },
    "prepare_audio": {
        "search": "rank_sfx", "lines": "find_lines", "separate": "separate_audio", "narrate": "narrate_local",
    },
    "search_online": {
        "search": "search_provider", "inspect_provider": "inspect_provider_overlay",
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
        raise ValueError("Use search_online for providers: search, inspect_provider or import_provider.")


class RoutedActions:
    """Own a private registry for this editing session."""

    def __init__(self, workspace):
        from mcp.server.fastmcp.tools import ToolManager

        from clipflow.agent.mcp.actions.vfx import register_vfx

        self.manager = ToolManager()
        self.get_context = None
        names = {name for group in ACTIONS.values() for name in group.values()}
        self.pending = {}
        register_operations(self, workspace)
        register_vfx(self, workspace)
        if missing := names.difference(self.pending):
            raise RuntimeError(f"Missing ClipFlow operations: {sorted(missing)}")

    def tool(self, **settings):
        """Keep reachable handlers. Their input and result contracts compile on first use."""
        def register(fn):
            name = settings.get("name", fn.__name__)
            self.pending[name] = fn, settings
            return fn

        return register

    def get(self, name):
        if name in self.pending:
            fn, settings = self.pending[name]
            self.manager.add_tool(fn, **settings)
            self.pending.pop(name, None)
        return self.manager.get_tool(name)

    async def call(self, group, action, options):
        """Reject unknown arguments before forwarding through the original MCP validation."""
        actions = ACTIONS.get(group, {})
        if action not in actions:
            raise ValueError(f"Unknown {group} action. Choose from {', '.join(actions)}.")
        name = actions[action]
        schema = self.get(name).parameters
        unknown = options.keys() - schema.get("properties", {}).keys()
        missing = set(schema.get("required", ())) - options.keys()
        if unknown or missing:
            raise ValueError(f"{group}.{action}: missing {sorted(missing)}, unknown {sorted(unknown)}.")
        if group != "search_online":
            require_local(options)
        return await self.invoke(name, options)

    async def invoke(self, name, options):
        """Forward the active request context for approvals and progress."""
        try:
            context = self.get_context() if self.get_context else None
            result = await self.manager.call_tool(name, options, context=context, convert_result=True)
        except ToolError as error:
            # The shared operations name tools this server does not offer.
            raise ToolError(agent_names(str(error))) from error
        return result[1] if isinstance(result, tuple) else result
