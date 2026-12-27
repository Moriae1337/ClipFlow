"""Find and download the exported ONNX models, which run without PyTorch."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional
from urllib.error import HTTPError
from urllib.parse import quote

from clipflow.core.files import StagingDirectory, publish_new
from clipflow.core.paths import model_directory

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
    """The published repository, its revision, and the size and SHA-256 of every file."""
    catalog = json.loads(Path(__file__).with_name("onnx_models.json").read_text(encoding="utf-8"))
    override = os.environ.get("CLIPFLOW_ONNX_SOURCE", "")
    match = re.fullmatch(r"([\w-][\w.-]*/[\w-][\w.-]*)@([0-9a-f]{40})", override)
    if match:
        catalog.update(repository=match[1], revision=match[2], private=True)
    return catalog


def _private_open(request, timeout):
    """Authenticate only the original Hub request, never the storage redirect."""
    from urllib.request import urlopen

    from huggingface_hub import get_token

    token = get_token()
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urlopen(request, timeout=timeout)


def published() -> bool:
    """Whether the exported models have an address to download from."""
    return bool(manifest()["repository"] and manifest()["revision"])


def _folder(profile: str, workspace) -> Path:
    if profile in ("rife", "film"):
        from clipflow.picture.rendering.enhance.interpolation import onnx_file

        return onnx_file(profile).parent
    if profile.startswith("upscale_"):
        from clipflow.picture.rendering.enhance.enhancement_models import model_folder

        return model_folder()
    if profile == "sam":
        return model_directory(os.environ.get("CLIPFLOW_SAM_DIR"), Path(".clipflow-models/segmentation"))
    if profile == "bandit":
        from clipflow.sound.bandit import BanditEffectsSeparator

        return BanditEffectsSeparator().onnx_file.parent
    if profile == "demucs":
        from clipflow.source.dialogue.demucs import onnx_file as demucs_file

        return demucs_file().parent
    from clipflow.core.workspace import Workspace
    from clipflow.sound.sfx.sound_search import model_directory as clap_directory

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


def exported(profile: str, workspace=None) -> list[Path]:
    """Return the files of an installed ONNX model, or an empty list when one is missing."""
    if profile == "semantic":
        from clipflow.source.catalog.encoder import exported_files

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


def report(profile: str, workspace=None) -> dict:
    """Describe an installed ONNX model as the other model reports do, or return an empty dict."""
    files = exported(profile, workspace)
    size = sum(os.path.getsize(path) for path in files)
    return dict(profile=profile, status="present", runtime="onnxruntime", weight_bytes=size, cache_hit=True) if files else {}


def fetch(profile: str, workspace=None, opener: Optional[Callable] = None) -> dict:
    """Download the missing files of one model and publish each after its hash matched."""
    from clipflow.setup.weights import stream

    if not published():
        return dict(profile=profile, status="error", error="not_published")
    source = manifest()
    if source.get("private") and opener is None:
        opener = _private_open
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
                error = stream(url, size, digest, staged, opener, done=done, total=total)
            except HTTPError as exc:
                exc.close()
                return dict(profile=profile, status="error", http_status=exc.code)
            except OSError:
                error = "network"
            if error:
                return dict(profile=profile, status="error", error=error)
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            publish_new(staged, folder / name)  # Fails instead of replacing a file that appeared meanwhile.
            done += size
    size = sum(size for size, _ in files.values())
    return dict(profile=profile, status="present", runtime="onnxruntime", weight_bytes=size, cache_hit=not missing)
