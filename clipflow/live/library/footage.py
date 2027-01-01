"""List the videos and songs the agent opened for one edit."""

from pathlib import Path
from typing import Optional

from clipflow.core.workspace import VIDEO_SUFFIXES, Workspace
from clipflow.live.review import journal


def _resolve(roots: list[Path], name: str) -> Optional[Path]:
    """Find a file by its workspace path or its `shared:`/`project:` reference."""
    for root in roots:
        try:
            workspace = Workspace(root)
            if ":" in name[2:]:
                video = Path(name).suffix.lower() in VIDEO_SUFFIXES
                return workspace.visual_asset(name) if video else workspace.sound_effect(name)
            path = (root / name).resolve()
            if path.is_file():
                return path
        except (OSError, ValueError):
            continue
    return None


def footage(base: Path, folder: Path, session: Optional[str]) -> list[dict]:
    """List songs, then videos, in the order the agent first opened them.

    Args:
        folder: The Live folder. Names start two folders above it, or at the workspace `base`.
    """
    roots, root = list(dict.fromkeys((folder.parent.parent, base))), base.resolve()
    songs: dict[Path, dict] = {}
    videos: dict[Path, dict] = {}
    for name in journal.files(folder, session):
        # WAV files are the agent's own mixes and effects.
        if Path(name).suffix.lower() == ".wav" or not (path := _resolve(roots, name)):
            continue
        video = path.suffix.lower() in VIDEO_SUFFIXES
        # The agent's tools take a path from the workspace when the file lies there.
        reference = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        (videos if video else songs)[path] = dict(
            key=str(path), kind="shot" if video else "music", path=str(path), title=path.stem, meta=path.name,
            source="footage", reference=reference)
    return [*songs.values(), *videos.values()]
