"""Resolve trusted shared font files and configure the ASS renderer."""

from pathlib import Path
from typing import Optional

from clipflow.infrastructure.data_paths import data_root

PREFIX = "shared:fonts/"


def shared_directory() -> Optional[Path]:
    """Allow a flat font-only directory because libass scans every entry."""
    data = data_root()
    if data is None:
        return None
    folder = data / "fonts"
    if not folder.is_dir():
        return None
    if folder.resolve() != folder:
        raise ValueError("Use a direct shared fonts directory")
    for path in folder.iterdir():
        if path.suffix.lower() not in {".ttf", ".otf"} or not path.is_file() or path.resolve() != path:
            raise ValueError("Keep only direct TTF or OTF files in the shared fonts directory")
    return folder


def shared_file(reference: str) -> Path:
    """Resolve a single explicit filename without falling back to installed faces."""
    name = reference.removeprefix(PREFIX)
    if not name or any(c in name for c in "/\\:") or Path(name).suffix.lower() not in {".ttf", ".otf"}:
        raise ValueError("Expected one shared TTF or OTF filename")
    folder = shared_directory()
    if folder is None or not (folder / name).is_file():
        raise ValueError(f"Missing shared font: {name}")
    return folder / name


def ass_fonts() -> str:
    """Escape the font path for the FFmpeg option and filtergraph parsers."""
    folder = shared_directory()
    if folder is None:
        return ""

    def escape(value: str, special: str) -> str:
        return "".join("\\" + char if char in special else char for char in value)

    option = escape(folder.as_posix(), "\\':")
    return ":fontsdir=" + escape(option, "\\'[],;")
