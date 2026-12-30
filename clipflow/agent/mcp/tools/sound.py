"""Voice, audio preparation and sound libraries."""

from typing import Literal

from anyio.to_thread import run_sync


async def _separate_ranges(workspace, options):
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
            takes.append(await run_sync(separate_audio, workspace, options["path"], start, end,
                                        options.get("model", "bandit")))
        except (ValueError, OSError, RuntimeError, ImportError) as error:
            takes.append({"range": [start, end], "error": str(error)})
    if all("error" in take for take in takes):
        raise ValueError(takes[0]["error"])
    return {"takes": takes}


def register_sound(server, workspace, actions, local):
    """Bind voice, audio preparation and sound libraries."""
    from mcp.types import ToolAnnotations

    @server.tool(structured_output=False, annotations=local)
    async def prepare_audio(
        options: dict,
        action: Literal["separate", "search", "lines", "narrate"] = "separate",
    ):
        """Separate stems with path and start/end seconds or up to four ranges=[[start,end]].
        Search local SFX by English query. Use narrate for WAV or Windows voices.
        For lines use video, optional start/end and include_details=true for word times."""
        if action == "separate":
            if "ranges" in options:
                return await _separate_ranges(workspace, options)
            if options.get("model") in ("auto", "adaptive") and any(
                type(options.get(key)) not in (int, float) for key in ("start", "end")
            ):
                raise ValueError("Use path, start, end and model")
        return await actions.call("prepare_audio", action, options)

    @server.tool(structured_output=False, annotations=ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, openWorldHint=True))
    async def search_online(action: str, options: dict):
        """Online only on request. Send descriptions, never paths or secrets.
        Use search with provider=openverse, freesound or pixabay. For Pixabay use inspect_provider or import_provider.
        compare_enhancement downloads weights with download=true.
        Paid speech uses narrate, elevenlabs_voices. fish_status checks access without synthesis."""
        from clipflow.setup import api_keys

        await run_sync(api_keys.refresh)
        return await actions.call("search_online", action, options)
