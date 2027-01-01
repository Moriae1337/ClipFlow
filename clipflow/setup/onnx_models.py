"""Find and download the exported ONNX models, which run without PyTorch."""

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import quote

from clipflow.core.files import StagingDirectory, publish_new
from clipflow.core.workspace import Workspace
from clipflow.setup import downloads, settings

# Folder of the published repository and its files, where `*` stands for anything.
_PUBLISHED = {
    "rife": ("interpolation", "rife46.onnx"),
    "film": ("interpolation", "film.onnx"),
    "upscale_anime": ("enhancement", "anime.onnx"),
    "upscale_general": ("enhancement", "general.onnx"),
    "upscale_realbasicvsr": ("enhancement", "realbasicvsr-*"),
    "sam": ("segmentation", "*"),
    "demucs": ("dialogue", "htdemucs.onnx"),
    "bandit": ("bandit", "*"),
    "clap": ("clap", "*"),
}
PROFILES = (*_PUBLISHED, "semantic")  # MiniLM's authors publish its export themselves.


@lru_cache(maxsize=1)
def manifest() -> dict:
    """Return the published repository, its revision, and the size and SHA-256 of every file."""
    return json.loads(Path(__file__).with_name("onnx_models.json").read_text(encoding="utf-8"))


def published() -> bool:
    """Return whether the exported models have an address to download from."""
    return bool(manifest()["repository"] and manifest()["revision"])


def _folder(profile: str, workspace: Optional[Workspace]) -> Path:
    """Return the folder where one model belongs."""
    if profile in ("rife", "film"):
        from clipflow.picture.rendering.enhance.interpolation import onnx_file

        return onnx_file(profile).parent
    if profile.startswith("upscale_"):
        from clipflow.picture.rendering.enhance.enhancement import model_folder

        return model_folder()
    if profile == "sam":
        return settings.model_folder("CLIPFLOW_SAM_DIR")
    if profile == "bandit":
        from clipflow.sound.separation.bandit import BanditEffectsSeparator

        return BanditEffectsSeparator().onnx_file.parent
    if profile == "demucs":
        from clipflow.sound.separation.demucs import onnx_file as demucs_file

        return demucs_file().parent
    from clipflow.sound.search.clap import model_directory as clap_directory

    return clap_directory(workspace if workspace is not None else Workspace(Path.cwd()))


def _files(profile: str) -> dict[str, tuple[int, str]]:
    """Map each file of a model, relative to its folder, to its size and SHA-256."""
    root, pattern = _PUBLISHED[profile]
    found = {}
    for name, entry in manifest()["files"].items():
        top, _, rest = name.partition("/")
        if top == root and Path(rest).match(pattern):
            found[rest] = entry["bytes"], entry["sha256"]
    return found


def exported(profile: str, workspace: Optional[Workspace] = None) -> list[Path]:
    """Return the files of an installed ONNX model, or an empty list when one is missing."""
    if profile == "semantic":
        from clipflow.picture.overlays.encoder import exported_files

        return list(exported_files() or ())
    if profile not in _PUBLISHED:
        return []
    if profile == "sam":  # Each size of SAM works alone.
        from clipflow.picture.segmentation.sam2_backend import onnx_folder

        folder = onnx_folder("balanced")
        return sorted(folder.iterdir()) if folder else []
    try:
        folder = _folder(profile, workspace)
    except (OSError, ValueError):
        return []
    files = [folder / name for name in _files(profile)]
    return files if all(path.is_file() for path in files) else []


def report(profile: str, workspace: Optional[Workspace] = None) -> dict:
    """Describe an installed ONNX model as the other model reports do, or return an empty dict."""
    files = exported(profile, workspace)
    size = sum(os.path.getsize(path) for path in files)
    return dict(profile=profile, status="present", runtime="onnxruntime", weight_bytes=size, cache_hit=True) if files else {}


def fetch(profile: str, workspace: Optional[Workspace] = None, opener: Optional[Callable] = None) -> dict:
    """Download the missing files of one model and publish each after its hash matched.

    Args:
        profile: Name of the model.
        workspace: Project whose sound search model is meant, the current folder by default.
        opener: Replaces `urlopen`, with the same arguments.

    Returns:
        A report with `status` present, invalid (a file of another size is kept) or error.
    """
    if not published():
        return dict(profile=profile, status="error", error="not_published")
    source = manifest()
    folder, files = _folder(profile, workspace), _files(profile)
    wrong = [name for name, (size, _) in files.items()
             if (folder / name).exists() and (folder / name).stat().st_size != size]
    if wrong:
        return dict(profile=profile, status="invalid", invalid_files=wrong)
    missing = {name: entry for name, entry in files.items() if not (folder / name).exists()}
    total, done = sum(size for size, _ in missing.values()), 0
    folder.mkdir(parents=True, exist_ok=True)
    with StagingDirectory(dir=folder) as staging:
        for number, (name, (size, digest)) in enumerate(missing.items()):
            url = (f"https://huggingface.co/{source['repository']}/resolve/{source['revision']}/"
                   + quote(f"{_PUBLISHED[profile][0]}/{name}"))
            staged = Path(staging) / str(number)
            try:
                error = downloads.stream(url, size, digest, staged, opener, done=done, total=total)
            except OSError as exc:
                return dict(profile=profile, status="error", **downloads.failure(exc))
            if error:
                return dict(profile=profile, status="error", error=error)
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            publish_new(staged, folder / name)  # Fails instead of replacing a file that appeared meanwhile.
            done += size
    size = sum(size for size, _ in files.values())
    return dict(profile=profile, status="present", runtime="onnxruntime", weight_bytes=size, cache_hit=not missing)
