"""Handle the actions of the public tools: check the options of each one and run it."""

import json
import logging
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal, Optional
from uuid import uuid4

from anyio.to_thread import run_sync
from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata, func_metadata
from mcp.types import TextContent
from pydantic import Field, StrictBool, StrictInt

from clipflow.agent.mcp.replies import image_content, with_sheets
from clipflow.core.workspace import Workspace
from clipflow.editing.retiming import prepare_video
from clipflow.picture.overlays import catalog as overlays
from clipflow.picture.rendering.enhance import enhancement as upscaling
from clipflow.picture.segmentation import layer_masks
from clipflow.sound.speech.narration import narrate


def separate(workspace: Workspace, path: str, start: Optional[float] = None, end: Optional[float] = None,
             ranges: Annotated[Optional[list[tuple[float, float]]], Field(min_length=1, max_length=4)] = None,
             model: Literal["bandit", "demucs", "both", "auto"] = "bandit") -> dict:
    """Separate one source interval, or several in order while keeping finished ones when another fails."""
    from anyio.from_thread import check_cancelled

    from clipflow.sound.separation.separate import separate_audio

    if ranges is None:
        if start is None or end is None:
            raise ValueError("Use path with start and end, or with one to four [start, end] ranges")
        return separate_audio(workspace, path, start, end, model)
    if start is not None or end is not None:
        raise ValueError("Use either start and end or ranges")
    takes = []
    for first, last in ranges:
        check_cancelled()
        try:
            takes.append(separate_audio(workspace, path, first, last, model))
        except (ValueError, OSError, RuntimeError, ImportError) as error:
            takes.append({"range": [first, last], "error": str(error)})
    if all("error" in take for take in takes):
        raise ValueError(takes[0]["error"])
    return {"takes": takes}


def search_sounds(workspace: Workspace, query: str, folders: Optional[list[str]] = None, limit: int = 5,
                  refresh: bool = False, tags: Optional[list[str]] = None) -> dict:
    """Rank local sounds by an English description, optionally requiring every tag."""
    from clipflow.sound.search.search import rank_sfx

    return rank_sfx(workspace, query, folders, limit, refresh, tags)


def lines(workspace: Workspace, video: str, start: float = 0, end: float = 1e9, catalog_path: Optional[str] = None,
          include_details: bool = False) -> dict:
    """Transcribe speech on demand and return lines in source seconds."""
    from clipflow.editing.lines import find_lines

    return find_lines(workspace.video(video), start, end, catalog=workspace.catalog(catalog_path),
                      include_details=include_details)


def search_media(workspace: Workspace, provider: str, query: str, page: int = 1, limit: int | None = None) -> dict:
    """Search one explicitly selected provider using only a description."""
    if provider == "pixabay":
        from clipflow.picture.overlays import pixabay

        return pixabay.search_online(workspace, provider, query, page, 5 if limit is None else limit)
    if provider == "local":
        raise ValueError("Use prepare_audio.search for local sounds.")
    from clipflow.sound.search.online import search_online

    return search_online(provider, query, page, 10 if limit is None else limit)


def inspect_provider(workspace: Workspace, asset_id: str, frames: int = 6) -> list:
    """Cache the smallest Pixabay variant and sample its frames."""
    from clipflow.picture.overlays.pixabay import online_asset

    provider, key = online_asset(workspace, asset_id)
    return with_sheets(provider.inspect(key, frames), "Pixabay", "sampled frames")


def import_provider(workspace: Workspace, asset_id: str, quality: str) -> dict:
    """Download the chosen size of one Pixabay video and return its workspace path."""
    from clipflow.picture.overlays.pixabay import online_asset

    provider, key = online_asset(workspace, asset_id)
    return provider.import_asset(key, quality)


def elevenlabs_voices(workspace: Workspace) -> dict:
    """List the first 100 ElevenLabs voices without synthesis."""
    from clipflow.sound.speech.voices import eleven_voices

    return eleven_voices()


def fish_status(workspace: Workspace) -> dict:
    """Check Fish Audio access without synthesis or account details."""
    from clipflow.sound.speech.voices import check_fish

    return check_fish()


logger = logging.getLogger(__name__)

# Answer with lexical matches while the local encoder starts.
LOAD_SECONDS = 0.05


def catalog(
    workspace: Workspace,
    intent: Annotated[str, Field(max_length=300)] = "",
    page: Annotated[StrictInt, Field(ge=1)] = 1,
    limit: Annotated[StrictInt, Field(ge=1, le=8)] = 6,
    used: Annotated[list[str], Field(max_length=128)] | None = None,
    images: bool = True,
    types: Annotated[list[overlays.AssetType], Field(min_length=1, max_length=2)] | None = None,
    scope: overlays.Scope | None = None,
    fast: bool = False,
) -> list:
    """Rank project and shared overlays and pictures, or browse them without an intent."""
    result = overlays.catalog(workspace, intent, page=page, limit=limit, used=used or (), images=images, types=types,
                              scope=scope, fast=fast, load_seconds=LOAD_SECONDS)
    return with_sheets(result, "overlay", "each tile shows samples of one file")


def segment(workspace: Workspace, video: str, start_frame: int, duration_frames: int, seed_frame: int,
            box: tuple[float, float, float, float], mask_id: str = "",
            positive: Optional[list[tuple[float, float]]] = None,
            negative: Optional[list[tuple[float, float]]] = None,
            model: Literal["fast", "balanced"] = "balanced", ranked: bool = False, sheet: StrictBool = False) -> dict | list:
    """Track one CFR shot with SAM 2.1. Frames are absolute and zero-based. The box is in pixels."""
    report = layer_masks.segment(workspace, video, mask_id or "mask_" + uuid4().hex, start_frame, duration_frames,
                                 seed_frame, box, positive or [], negative or [], model, ranked=ranked)
    if not sheet:
        return report
    saved = TextContent(type="text", text=json.dumps(report, separators=(",", ":")))
    try:
        return [saved, *sequence(workspace, report["mask_id"])]
    except Exception as error:  # The saved mask must reach the agent even if its review fails.
        logger.warning("No mask sheet: %s", error)
        return [saved, TextContent(type="text", text="Mask saved. Retry review with sequence.")]


def sequence(workspace: Workspace, mask_id: str, frames: Optional[list[int]] = None, count: int = 5,
             video: Optional[str] = None) -> list:
    """Review one to eight absolute frames of a mask on one JPEG. Omit frames for automatic picks."""
    info, data = layer_masks.inspect_sequence(workspace, mask_id, frames, count, video)
    return [TextContent(type="text", text=json.dumps(info)), image_content(data)]


def _enhance(workspace: Workspace, video: str, operation: Callable[..., dict], **options: Any) -> dict:
    """Run one enlargement in a fresh folder and return workspace-relative paths."""
    source = workspace.video(video, allow_generated=True)
    folder = workspace.create_run("enhancement-" + uuid4().hex)
    result = operation(source, folder / "result.mp4", **options)
    return result | {key: Path(result[key]).relative_to(workspace.root).as_posix()
                     for key in ("output", "still") if key in result}


def compare_enhancement(workspace: Workspace, video: str,
                        models: Optional[list[Literal["lanczos", "general", "anime", "realbasicvsr"]]] = None,
                        seconds: float = 0, duration: float = 1, x: float = 0.5, y: float = 0.5,
                        scale: Literal[2, 3, 4] = 2, strength: float = 0.65,
                        device: Literal["auto", "cpu", "cuda"] = "auto", download: bool = False) -> dict:
    """Compare up to four models on one crop of at most three seconds, centered at x, y from 0 to 1."""
    return _enhance(workspace, video, upscaling.compare_enhancement, models=list(upscaling.MODELS) if models is None else models,
                    seconds=seconds, duration=duration, x=x, y=y, scale=scale, strength=strength, device=device,
                    download=download)


def enhance(workspace: Workspace, video: str, enhancement: upscaling.Enhancement) -> dict:
    """Export a 2x, 3x or 4x MP4 with copied audio."""
    return _enhance(workspace, video, upscaling.enhance_video, enhancement=enhancement)


# Only these handlers can be reached by an action name.
ACTIONS: dict[str, dict[str, Callable]] = {
    "edit_visuals": {
        "catalog": catalog, "segment": segment, "sequence": sequence, "prepare_video": prepare_video,
        "compare_enhancement": compare_enhancement, "enhance": enhance,
    },
    "prepare_audio": {
        "search": search_sounds, "lines": lines, "separate": separate, "narrate": narrate,
    },
    "search_online": {
        "search": search_media, "inspect_provider": inspect_provider, "import_provider": import_provider,
        "compare_enhancement": compare_enhancement, "narrate": narrate,
        "elevenlabs_voices": elevenlabs_voices, "fish_status": fish_status,
    },
}


@cache
def contract(handler: Callable) -> FuncMetadata:
    """Build the option checks of a handler on first use."""
    return func_metadata(handler, skip_names=["workspace"], structured_output=False)


def require_local(options: dict[str, Any]) -> None:
    """Keep network access in search_online, since clients approve a tool as a whole.

    Local searches and renders waited 23 minutes for reviews meant for online actions.
    """
    enhancement = options.get("enhancement")
    if options.get("download") or isinstance(enhancement, dict) and enhancement.get("download"):
        raise ValueError("Fetch missing weights with search_online(action='compare_enhancement', options with "
                         "download=true), then repeat this call without download.")


async def call(workspace: Workspace, group: str, action: str, options: dict) -> Any:
    """Reject unknown or invalid options, then run the handler in a worker thread."""
    actions = ACTIONS[group]
    if action not in actions:
        raise ValueError(f"Unknown {group} action. Choose from {', '.join(actions)}.")
    handler = actions[action]
    checks = contract(handler)
    fields = {field.alias or name: field for name, field in checks.arg_model.model_fields.items()}
    unknown = options.keys() - fields.keys()
    missing = {name for name, field in fields.items() if field.is_required()} - options.keys()
    if unknown or missing:
        raise ValueError(f"{group}.{action}: missing {sorted(missing)}, unknown {sorted(unknown)}. "
                         f"Options: {', '.join(fields)}.")
    if group != "search_online":
        require_local(options)
    values = checks.arg_model.model_validate(checks.pre_parse_json(options)).model_dump_one_level()
    # Check the parsed request because clients can also send it as a JSON string.
    if group != "search_online" and handler is narrate and values["request"].provider not in ("wav", "windows"):
        raise ValueError("Use search_online(action='narrate') for cloud voices, after the user approves "
                         "that service.")
    return await run_sync(lambda: handler(workspace, **values))
