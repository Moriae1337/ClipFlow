"""Summarize disk usage for the General and Models headers."""

import os
from pathlib import Path

from clipflow.core.files import direct
from clipflow.core.paths import cache_root, library_root, model_directory, workspace_id
from clipflow.live.edits import projects
from clipflow.live.window.widgets import amount


def display_size(size: int) -> str:
    if size < 1000:
        return f"{size} B"
    return f"{round(size / 1000)} KB" if size < 1_000_000 else amount(size)


def folders(base: Path) -> dict[str, Path]:
    base = base.resolve()
    cache = cache_root()
    return dict(
        cache=cache / "workspaces" / workspace_id(base) if cache else base / ".clipflow-cache",
        library=library_root() or base / ".clipflow-library",
        models=model_directory(None, base / ".clipflow-models" / "model").parent,
    )


# Approximate installed sizes in decimal MB for the default weights when no local measurement exists.
_MODEL_MB = {
    "whisper": 1600, "sound_search": 1200, "dialogue": 287, "demucs": 342, "masks": 526,
    "slow_motion": 32, "film": 207, "upscale_anime": 4, "upscale_general": 7,
    "upscale_realbasicvsr": 164, "semantic": 931,
}


def model_summary(features: list[dict]) -> str:
    """Use measured sizes where available and estimates for missing weights."""
    installed = total = 0
    estimated = False
    for feature in features:
        if feature["group"] != "local":
            continue
        size = (feature.get("removal") or {}).get("size")
        if not size:
            size = _MODEL_MB.get(feature["id"], 0) * 1_000_000
            estimated = True
        if feature["state"] == "ready":
            installed += size
        total += size
    prefix = "~" if estimated else ""
    return f"{display_size(installed)} installed  /  {prefix}{display_size(total)} total"


def _files(root: Path):
    if not root.is_dir():
        return
    direct(root)
    for parent, dirs, names in os.walk(root):
        folder = Path(parent)
        dirs[:] = [name for name in dirs if (folder / name).resolve() == folder / name]
        for name in names:
            path = folder / name
            if not path.is_symlink() and path.is_file():
                yield path


def summary(base: Path) -> str:
    """Count workspace previews and files in the library, cache and model folders once."""
    seen = set()
    total = 0
    for root in folders(base).values():
        for path in _files(root):
            if path not in seen:
                total += path.stat().st_size
                seen.add(path)
    for row in projects.scan(base):
        if row["kind"] == "previews":
            total += sum(p.stat().st_size for p in projects.previews(Path(row["root"])))
        else:
            total += row.get("size", 0)
    return f"Storage used  {display_size(total)}"
