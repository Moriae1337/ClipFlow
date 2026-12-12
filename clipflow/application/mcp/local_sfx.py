"""Search user-selected sound folders inside the MCP workspace."""

import os
from pathlib import Path

from clipflow.application.mcp.workspace import AUDIO_SUFFIXES, Workspace


class LocalSFX:
    """Match all query words against workspace-relative audio paths."""

    def __init__(self, workspace: Workspace, folders: list[str]):
        self.workspace = workspace
        self.folders = folders

    def search(self, query: str, page: int, limit: int) -> tuple[list[dict], bool]:
        """Deduplicate overlapping folders and skip links to other directories."""
        if not self.folders or any(not name.strip() for name in self.folders):
            raise ValueError("Select at least one sound folder")
        words = query.casefold().split()
        root = self.workspace.root
        matches = set()
        for name in self.folders:
            folder = self.workspace.contained(root / name)
            if not folder.is_dir():
                raise ValueError(f"Sound folder not found: {name}")
            for base, dirs, files in os.walk(folder):
                parent = Path(base)
                dirs[:] = [d for d in dirs if (parent / d).resolve() == parent / d]
                for filename in files:
                    path = parent / filename
                    if path.suffix.lower() not in AUDIO_SUFFIXES or path.is_symlink():
                        continue
                    relative = path.relative_to(root).as_posix()
                    if all(word in relative.casefold() for word in words) and path.is_file():
                        matches.add(self.workspace.audio(str(path)).relative_to(root).as_posix())
        paths = sorted(matches, key=lambda p: (p.casefold(), p))
        start = (page - 1) * limit
        results = [
            {"provider": "local", "title": Path(p).stem, "path": p, "license": None}
            for p in paths[start:start + limit]
        ]
        return results, start + limit < len(paths)
