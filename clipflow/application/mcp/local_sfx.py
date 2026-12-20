"""Search selected project and shared sound folders."""

import os
from pathlib import Path

from clipflow.application.mcp.workspace import AUDIO_SUFFIXES, SHARED_SFX, Workspace, shared_sfx_path


def _scan_error(error):
    """Prevent an incomplete scan from removing valid index entries."""
    raise error


class LocalSFX:
    """Match all query words against portable sound paths."""

    def __init__(self, workspace: Workspace, folders: list[str]):
        self.workspace = workspace
        self.folders = folders

    def roots(self):
        """Resolve selected folders on each lookup, including shared library rebindings."""
        if not self.folders or any(not name.strip() for name in self.folders):
            raise ValueError("Select at least one sound folder")
        roots = set()
        for name in self.folders:
            shared = name == SHARED_SFX or name.startswith(SHARED_SFX + "/")
            if shared:
                root, folder = shared_sfx_path(name)
            else:
                root = self.workspace.root
                folder = self.workspace.contained(root / name)
            if not folder.is_dir():
                raise ValueError(f"Sound folder not found: {name}")
            roots.add((shared, root, folder))
        return sorted(roots)

    def _matching_paths(self, query: str, check=None) -> list[str]:
        """Collect unique matching sound paths in stable order."""
        words = query.casefold().split()
        matches = set()
        for shared, root, folder in self.roots():
            for base, dirs, files in os.walk(folder, onerror=_scan_error):
                if check:
                    check()
                parent = Path(base)
                dirs[:] = [d for d in dirs if not d.startswith(".sfx-stage-") and (parent / d).resolve() == parent / d]
                for filename in files:
                    if check:
                        check()
                    path = parent / filename
                    if path.suffix.lower() not in AUDIO_SUFFIXES or path.is_symlink():
                        continue
                    relative = path.relative_to(root).as_posix()
                    if all(word in relative.casefold() for word in words) and path.is_file():
                        if shared:
                            if path.resolve() == path:
                                matches.add(f"{SHARED_SFX}/{relative}")
                        else:
                            matches.add(self.workspace.audio(str(path)).relative_to(root).as_posix())
        return sorted(matches, key=lambda p: (p.casefold(), p))

    @staticmethod
    def _rows(paths: list[str]) -> list[dict]:
        """Build portable local sound references."""
        return [
            {
                "provider": "local",
                "title": Path(path).stem,
                "path": path,
                "license": None,
            }
            for path in paths
        ]

    def search(
        self, query: str, page: int, limit: int
    ) -> tuple[list[dict], bool]:
        """Return one page of matching sound paths."""
        paths = self._matching_paths(query)
        start = (page - 1) * limit
        return (
            self._rows(paths[start:start + limit]),
            start + limit < len(paths),
        )

    def candidates(self, *, check=None) -> list[dict]:
        """Return every eligible sound for local ranking."""
        return self._rows(self._matching_paths("", check))
