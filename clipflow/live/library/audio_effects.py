"""Browse reusable Python audio effects without loading user code."""

from pathlib import Path

from clipflow.core.files import direct
from clipflow.core.paths import library_root


def stamp(base: Path) -> tuple:
    """Watch for modules added or removed in either library."""
    folders: list[tuple[str, int | None]] = []
    for root in (base / ".clipflow-library", library_root()):
        if root:
            path = root / "audio-effects"
            try:
                folders.append((str(path), direct(path).stat().st_mtime_ns))
            except (OSError, ValueError):
                folders.append((str(path), None))
    return tuple(folders)


def listing(folders: tuple) -> list[dict]:
    """List modules by scope and filename for Live notes."""
    rows = []
    for scope, (folder, modified) in zip(("project", "personal"), folders):
        if modified is None:
            continue
        for path in sorted(Path(folder).glob("*.py")):
            try:
                if path.name.startswith(("_", ".")) or not direct(path).is_file() or path.stat().st_nlink != 1:
                    continue
            except (OSError, ValueError):
                continue
            rows.append(dict(key=f"audio:{scope}:{path.name}", kind="audio_effect", scope=scope,
                             path=str(path), title=path.stem.replace("_", " "),
                             meta=f"Python  /  {scope}", description=path.name))
    return rows
