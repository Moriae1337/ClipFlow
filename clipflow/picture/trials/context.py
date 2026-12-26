"""Remember the last visual trial and share it between the server and Python edits."""

import os
from contextvars import ContextVar
from time import time

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from clipflow.core.contracts.effects.compositing import BlendMode
from clipflow.core.contracts.scalar_curve import ScalarCurve
from clipflow.core.files import digest_json, write_json_atomic


class BlendSource(BaseModel):
    """Upper image or video layer. Use the same path with another in-point to blend two shots."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    path: str = Field(min_length=1)
    source_start_seconds: float = Field(default=0.0, ge=0)
    peak_frame: StrictInt | None = Field(default=None, ge=0)
    opacity: float | ScalarCurve = 0.5


def supports_layer_trial(item):
    """Allow stacks and recipes that the shot renderer can resolve from a single clip."""
    return (
        item["route"] in ("stack", "recipe", "transition")
        and "shot" in item["placements"]
        and set(item["requires"]) <= {"frame", "frame_history"}
    )


def trial_context(page):
    """Keep the compatible treatment IDs and first layer from one catalog response."""
    if not page.get("layer_trials"):
        return None
    matches = frozenset(item["id"] for item in page["items"] if supports_layer_trial(item))
    return matches, page["layer_trials"][0]


def suggested_layer(context, candidates, combine, cut_frame, images, movie, overlay):
    """Select at most one optional pairing, preserving the requested order."""
    suggestion = None
    if (
        combine is None
        and cut_frame is None
        and (images or movie)
        and context
        and all(isinstance(key, str) for key in candidates)
    ):
        trial = context[1]
        match = next((i for i, key in enumerate(candidates, 1) if key in context[0]), None)
        if match and overlay is None:
            suggestion = (match, trial["candidates"][1], BlendSource(**trial["overlay"]))
        elif (
            match == 1 and len(candidates) == 2
            and overlay is not None
            and overlay.path == trial["overlay"]["path"]
            and candidates[1].startswith("blend:")
        ):
            suggestion = (match, candidates[1], overlay)
    return suggestion


SESSION_TTL = 15 * 60
hook_session = ContextVar("clipflow_visual_session", default=None)


class _Hint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    created: float
    matches: list[str] = Field(min_length=1, max_length=8)
    path: str
    mode: BlendMode
    revision: str
    search: str | None = None


def search_digest(intent, *, category="", page=1, limit=6, used=(), placement=None, types=None, scope=None):
    """Identify the ranking request without retaining free text or preview settings."""
    return digest_json([intent.strip(), category, page, limit, list(used or ()), placement, types, scope])


def session_key():
    """Use the workflow session prefix or a common launcher-provided identifier."""
    bound = hook_session.get()
    if bound == "":
        return ""
    value = os.getenv("CLIPFLOW_SEARCH_SESSION")
    if not value and bound:
        return bound
    value = value or os.getenv("CODEX_THREAD_ID") or os.getenv("CLAUDE_CODE_SESSION_ID")
    return digest_json([value])[:16] if value else None


def _revision(ws, reference):
    if not reference.startswith(("overlays/", "assets/", "shared:overlays/", "shared:assets/", "project:")):
        raise ValueError("Expected a catalog reference.")
    if ".." in reference.split("/") or "\\" in reference:
        raise ValueError("Invalid catalog path.")
    path = ws.visual_asset(reference)
    stat = path.stat()
    return digest_json([str(path), stat.st_size, stat.st_mtime_ns])


def _path(ws, key):
    return ws.cache_path("visual-trials", digest_json([str(ws.root), key]) + ".json")


def publish_trial(ws, key, context, search=None):
    """Replace the previous hint, including when a new page has no eligible layer."""
    if not key:
        return False
    data = None
    if context:
        matches, trial = context
        path = trial["overlay"]["path"]
        try:
            data = _Hint(
                search=search,
                created=time(), matches=sorted(matches, key=lambda name: (name != trial["candidates"][0], name)), path=path,
                mode=trial["candidates"][1].removeprefix("blend:"), revision=_revision(ws, path),
            ).model_dump()
        except (OSError, ValueError):
            pass
    try:
        write_json_atomic(_path(ws, key), data)
        return True
    except (OSError, ValueError):
        return False


def read_trial(ws, key, search=None):
    """Discard expired, invalid or rebound media before offering a preview."""
    if not key:
        return None
    try:
        with _path(ws, key).open("rb") as stream:
            data = stream.read(32769)
        if len(data) > 32768 or data == b"null":
            return None
        hint = _Hint.model_validate_json(data)
        if search is not None and search != hint.search:
            return None
        if not 0 <= time() - hint.created <= SESSION_TTL or _revision(ws, hint.path) != hint.revision:
            return None
    except (OSError, ValueError):
        return None
    return frozenset(hint.matches), {
        "candidates": [hint.matches[0], "blend:" + hint.mode], "overlay": {"path": hint.path},
    }
