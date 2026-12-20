"""Route overlay discovery, inspection and acquisition independently."""

from typing import Protocol

from clipflow.application.mcp.local_overlays import LocalOverlays
from clipflow.application.mcp.workspace import Workspace


class OverlayProvider(Protocol):
    """Expose one library using provider-local keys."""

    def search(self, query: str, page: int, limit: int) -> dict: ...
    def inspect(self, key: str, frames: int) -> dict: ...
    def import_asset(self, key: str) -> dict: ...


def registry(workspace: Workspace, folders: list[str] | None = None) -> dict[str, OverlayProvider]:
    """Bind local search roots without enabling network access."""
    return {"local": LocalOverlays(workspace, folders)}


def search_online(workspace: Workspace, provider: str, query: str, page: int, limit: int) -> dict:
    """Keep network access outside the local search route."""
    from clipflow.application.mcp.pixabay_overlays import PixabayOverlays

    if provider != "pixabay":
        raise ValueError("Expected online overlay provider pixabay")
    return PixabayOverlays(workspace).search(query, page, limit)


def online_asset(workspace: Workspace, asset_id: str):
    """Bind only explicitly qualified online video IDs."""
    from clipflow.application.mcp.pixabay_overlays import PixabayOverlays

    provider, _, key = asset_id.partition(":")
    if provider != "pixabay" or not key:
        raise ValueError("Expected pixabay:<video ID>")
    return PixabayOverlays(workspace), key


def resolve(providers: dict[str, OverlayProvider], asset_id: str) -> tuple[OverlayProvider, str]:
    """Resolve a qualified ID without falling back to a different library."""
    if asset_id.startswith("shared:") and "local" in providers:
        return providers["local"], asset_id
    name, sep, key = asset_id.partition(":")
    if name == "local" and key.startswith("shared:"):
        raise ValueError("Use the original shared asset ID")
    if not sep or not key or name not in providers:
        raise ValueError("Unknown overlay provider or invalid asset ID")
    return providers[name], key
