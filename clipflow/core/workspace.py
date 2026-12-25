"""Constrain MCP media and output paths to an explicit local workspace."""

import re
from pathlib import Path
from typing import Optional, Union

from clipflow.core import project_folder
from clipflow.core.files import direct
from clipflow.core.paths import (
    asset_directory,
    cache_root,
    configured_catalog,
    previous_catalog,
    workspace_id,
)

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".aac", ".m4a", ".ogg", ".opus"}


SHARED_SFX = "shared:sfx"
VISUAL_ROOTS = ("overlays", "assets")
STILL_SUFFIXES = {".png", ".jpeg", ".jpg", ".webp"}


def _library(kind: str) -> Optional[Path]:
    folder = asset_directory(kind)
    if folder is None or folder.resolve() != folder or not folder.is_dir():
        return None
    return folder


def shared_sfx_root() -> Optional[Path]:
    """Find the configured sound library without creating directories."""
    return _library("sfx")


def _shared_path(reference: str, kind: str) -> tuple[Path, Path]:
    root = _library(kind)
    if root is None:
        raise ValueError(f"Shared {kind} library unavailable")
    parts = reference.split("/")
    if parts[0] != f"shared:{kind}" or any(
        part in {"", ".", ".."} or ":" in part or "\\" in part for part in parts[1:]
    ):
        raise ValueError("Invalid shared asset reference")
    path = root.joinpath(*parts[1:])
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError("Shared assets must stay inside their library without redirects")
    return root, path


def shared_sfx_path(reference: str) -> tuple[Path, Path]:
    """Resolve a portable sound reference within the shared effects library."""
    return _shared_path(reference, "sfx")


class Workspace:
    """Resolve local media and allocate new runs without following external links."""

    detached_sfx = False

    def __init__(self, root: Path):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Workspace root must be a directory")
        self.sfx_index = None  # Started by the first sound search; the session closes it.

    def contained(self, path: Path) -> Path:
        """Resolve a path and reject traversal, symlinks, or junctions outside root."""
        path = Path(path)
        resolved = path.resolve()
        text = str(resolved)
        # Windows may report a local path in extended-length form (\\?\C:\...); it is the same path.
        if text.startswith("\\\\?\\") and not text.startswith("\\\\?\\UNC\\"):
            resolved = Path(text[4:])
        # A file deleted during the check (NTFS: \\?\C:\$Extend\$Deleted\...) is judged by its folder.
        if not resolved.exists() and not path.is_symlink():
            resolved = path.absolute().parent.resolve() / path.name
        try:
            resolved.relative_to(self.root)
        except ValueError:
            raise ValueError("Path must remain inside the configured workspace") from None
        return resolved

    def direct(self, path: Path) -> Path:
        """Return a workspace path unless a link or junction leads it elsewhere, even inside the workspace."""
        if self.contained(path) != path:
            raise ValueError(f"Expected a direct workspace path without links: {path.name}")
        return path

    def document(self, name: Union[str, Path], suffix: str, mib: int) -> Path:
        """Resolve an existing workspace document by its ending, refusing one over `mib` MiB."""
        path = self.contained(self.root / name)
        if not path.name.lower().endswith(suffix) or not path.is_file() or path.stat().st_size > mib * 1024 * 1024:
            raise ValueError(f"Expected an existing workspace {suffix} file up to {mib} MiB.")
        return path

    def catalog(self, value: Optional[Union[str, Path]] = None) -> Path:
        """Allow workspace files, the shared library database and this workspace's earlier one."""
        if value:
            path = self.root / value
            if path.is_relative_to(self.root):
                return self.contained(path)
            if path in (configured_catalog(), previous_catalog(self.root)):
                return path
            return self.contained(path)
        configured = configured_catalog()
        if configured is not None:
            return configured
        return self.contained(self.root / ".clipflow-library" / "catalog.sqlite3")

    def cache_path(self, *parts: str) -> Path:
        """Keep derived entries in a private namespace for this workspace."""
        if not parts or any(not re.fullmatch(r"[a-zA-Z0-9_-]+(?:[.]json)?", p) for p in parts):
            raise ValueError("Invalid cache path")
        root = cache_root()
        if root is None:
            return self.contained(self.root.joinpath(".clipflow-cache", *parts))
        identity = workspace_id(self.root)
        return direct(root.joinpath("workspaces", identity, *parts), "cache")

    def portable(self, path: str) -> str:
        """Shorten an absolute path inside the workspace to its relative form. Leave any other path unchanged."""
        if not Path(path).is_absolute():
            return path
        return self.contained(Path(path)).relative_to(self.root).as_posix()

    def _media(self, path: str, suffixes: set) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = self.contained(candidate)
        if resolved.suffix.lower() not in suffixes:
            raise ValueError("Expected a supported media file")
        if not resolved.is_file():
            raise FileNotFoundError(f"Media file not found: {resolved}")
        return resolved

    def video(self, path: str, allow_generated: bool = False) -> Path:
        """Resolve source video; generated previews require explicit opt-in."""
        source = self._media(path, VIDEO_SUFFIXES)
        if not allow_generated and source.with_suffix(".edit_plan.json").is_file():
            raise ValueError("Refusing generated preview as source; enable allow_generated_inputs explicitly")
        return source

    def audio(self, path: str) -> Path:
        """Resolve a music source from the audio-file allowlist."""
        return self._media(path, AUDIO_SUFFIXES)

    def sound_effect(self, path: str) -> Path:
        """Read a local sound, a project folder file or a shared SFX reference without widening general audio access."""
        if path.startswith(project_folder.PREFIX):
            _, source = project_folder.resolve(path)
            if source.suffix.lower() not in AUDIO_SUFFIXES or not source.is_file():
                raise ValueError("Expected a sound file in the project folder")
            return source
        if not path.startswith(SHARED_SFX + "/"):
            return self.audio(path)
        _, source = shared_sfx_path(path)
        if source.suffix.lower() not in AUDIO_SUFFIXES or not source.is_file():
            raise ValueError("Expected a shared sound effect file")
        return source

    def visual_asset(self, path: str, *, video: bool = True) -> Path:
        """Resolve a workspace file or a reference under a configured visual library."""
        suffixes = STILL_SUFFIXES | VIDEO_SUFFIXES if video else STILL_SUFFIXES
        if path.startswith(project_folder.PREFIX):
            _, source = project_folder.resolve(path)
            if source.suffix.lower() not in suffixes or not source.is_file():
                raise ValueError("Expected a supported visual file in the project folder")
            return source
        if path.startswith("shared:"):
            kind = path.partition("/")[0].removeprefix("shared:")
            if kind not in VISUAL_ROOTS:
                raise ValueError("Unknown shared visual library")
            _, source = _shared_path(path, kind)
            if source.suffix.lower() not in suffixes or not source.is_file():
                raise ValueError("Expected a supported shared visual file")
            return source
        return self._media(path, suffixes)

    def overlay(self, path: str) -> Path:
        """Resolve a still image without broadening the video workspace."""
        return self.visual_asset(path, video=False)

    def create_run(self, job_id: str) -> Path:
        """Create a fresh output directory without reusing existing results."""
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", job_id):
            raise ValueError("Invalid run identifier")
        directory = self.contained(self.root / "output" / "mcp" / job_id)
        directory.mkdir(parents=True, exist_ok=False)
        return self.contained(directory)
