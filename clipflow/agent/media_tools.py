"""Preview and import online overlays and inspect workspace color."""

from clipflow.core.workspace import Workspace


def inspect_provider_overlay(workspace: Workspace, asset_id: str, frames: int = 6) -> dict:
    """Preview a single online candidate."""
    from clipflow.picture.overlays.pixabay import online_asset

    provider, key = online_asset(workspace, asset_id)
    return provider.inspect(key, frames)


def import_provider_overlay(workspace: Workspace, asset_id: str, quality: str) -> dict:
    """Acquire the chosen size and return a workspace path."""
    from clipflow.picture.overlays.pixabay import online_asset

    provider, key = online_asset(workspace, asset_id)
    return provider.import_asset(key, quality)


def analyze_color(workspace: Workspace, video: str, timestamps: list[float], colors: int = 5) -> dict:
    """Measure color on workspace footage or a rendered preview."""
    from clipflow.picture.rendering.color import analyze_color

    path = workspace.video(video, allow_generated=True)
    return analyze_color(path, timestamps, colors)
