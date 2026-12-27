"""Remove a downloaded model from disk: exactly the files ClipFlow uses, and only from places it manages."""

import os
from pathlib import Path
from typing import Optional

from clipflow.core.paths import model_directory
from clipflow.setup import downloads, settings

# profile: (folder setting, folder name in the model store, what stops working); Hub models have no folder.
MODELS = {
    "whisper": (None, None, "Next time an edit needs speech, it waits for Whisper to download."),
    "clap": ("CLIPFLOW_CLAP_DIR", "clap", "The agent won't find sounds by description."),
    "bandit": ("CLIPFLOW_BANDIT_DIR", "bandit", "The agent won't split sound into voice, music and effects."),
    "demucs": (None, None, "The agent won't clean up single voice lines."),
    "sam": ("CLIPFLOW_SAM_DIR", "segmentation", "The agent won't cut out people and objects."),
    "rife": ("CLIPFLOW_VFI_DIR", "interpolation", "Slow motion will use FILM, if you have it."),
    "film": ("CLIPFLOW_VFI_DIR", "interpolation", "Slow motion will use RIFE, if you have it."),
    "upscale_anime": ("CLIPFLOW_ENHANCEMENT_DIR", "enhancement", "Anime gets plain upscaling."),
    "upscale_general": ("CLIPFLOW_ENHANCEMENT_DIR", "enhancement", "Live action gets plain upscaling."),
    "upscale_realbasicvsr": ("CLIPFLOW_ENHANCEMENT_DIR", "enhancement", "Compressed video won't be cleaned up."),
    "semantic": (None, None, "Visual effect search will use keywords only."),
}
_LEGACY_DEMUCS = "955717e8-8726e21a.th"  # Older ClipFlow versions downloaded this copy into torch's cache.


def _names(profile: str) -> list[str]:
    if profile == "clap":
        from clipflow.setup.clap import SHA256
        from clipflow.sound.sfx.indexing.clap_audio import FILES as exports

        return [*SHA256, *exports]
    if profile in ("sam", "bandit"):
        from clipflow.setup.weights import FILES

        name = FILES[profile][2]
        if profile == "bandit":
            return [name, str(Path(name).with_suffix(".onnx"))]
        from clipflow.picture.segmentation.sam2_onnx import CONSTANTS, GRAPHS

        return [name, *(f"onnx_tiny_{size}/{file}" for size in (512, 1024)
                        for file in (*(f"{graph}.onnx" for graph in GRAPHS), CONSTANTS))]
    if profile.startswith("upscale_"):
        from clipflow.picture.rendering.enhance.onnx_picture import files

        key = profile.removeprefix("upscale_")
        return [f"{key}.pth", *(path.name for path in files(key, Path()))]
    return dict(rife=["rife46.bin", "rife46.onnx"], film=["film.npz", "film.onnx"])[profile]


def _hub(profile: str):
    """The Hub cache's own deletion plan for the used revision, with its files, or None when it is absent."""
    from clipflow.setup.models import model_snapshot

    try:
        from huggingface_hub import scan_cache_dir

        snapshot = model_snapshot(profile, True)
        cache = scan_cache_dir(snapshot.parents[2])
    except (ImportError, OSError, ValueError):
        return None
    files = {file.blob_path for repo in cache.repos for revision in repo.revisions
             if revision.commit_hash == snapshot.name for file in revision.files}
    return cache.delete_revisions(snapshot.name), files, snapshot


def _legacy_demucs() -> Path:
    home = os.getenv("TORCH_HOME") or os.path.join(os.getenv("XDG_CACHE_HOME") or "~/.cache", "torch")
    return Path(home).expanduser() / "hub/checkpoints" / _LEGACY_DEMUCS


def _separate_demucs() -> list[Path]:
    """The Demucs files outside the Hub cache."""
    from clipflow.source.dialogue.demucs import onnx_file

    return [path for path in (_legacy_demucs(), onnx_file()) if path.is_file() and not path.is_symlink()]


def _files(profile: str, folder: Path) -> list[Path]:
    """The model's files in `folder` and in older per-checkout stores, which would otherwise be offered again."""
    name = MODELS[profile][1]
    if name is None:
        return []
    folders = [folder, Path.cwd() / ".clipflow-models" / name, settings.CHECKOUT_MODELS / name]
    return [path for place in dict.fromkeys(p.absolute() for p in folders)
            for path in (place / file for file in _names(profile)) if path.is_file() and not path.is_symlink()]


def plan(profile: str) -> Optional[dict]:
    """Describe what `remove` would do now, or None when there is nothing it may remove.

    Returns:
        `kind` `delete` or `forget` (a folder the person chose keeps its files), `folders`, `size`
        in bytes, `shared` for caches other programs use, and `impact`.
    """
    key, name, impact = MODELS[profile]
    if key is None or name is None:
        found = _hub(profile)
        extra = _separate_demucs() if profile == "demucs" else []
        if not found and not extra:
            return None
        folders = [str(found[2].parents[1])] if found else []
        size = (found[0].expected_freed_size if found else 0) + sum(p.stat().st_size for p in extra)
        return dict(kind="delete", folders=folders + [str(p) for p in extra], size=size, shared=True, impact=impact)
    default = model_directory(None, Path(".clipflow-models") / name).absolute()
    folder = Path(os.environ.get(key) or default).absolute()
    if folder != default and ".clipflow-models" not in folder.parts:
        if not settings.load().get(key) or os.environ.get(key) != settings.load()[key]:
            return None  # Set outside ClipFlow's settings.
        return dict(kind="forget", folders=[str(folder)], size=0, shared=False, impact=impact)
    if profile == "clap" and folder.is_dir() and {p.name for p in folder.iterdir()} - set(_names(profile)):
        return None  # The folder holds something else too; an incomplete model there could not be replaced.
    files = _files(profile, folder)
    if not files:
        return None
    return dict(kind="delete", folders=list(dict.fromkeys(str(p.parent) for p in files)),
                size=sum(p.stat().st_size for p in files), shared=False, impact=impact)


def _check_free(files) -> None:
    """Fail before anything is deleted when another program holds a file open (Windows)."""
    for path in files:
        try:
            os.rename(path, path)
        except PermissionError:
            raise ValueError("Another program is using this model. Close it or wait, then try again.") from None


def remove(profile: str) -> dict:
    """Delete one model, or stop using a folder the person chose.

    Returns:
        The carried-out `plan`.

    Raises:
        ValueError: If the model is downloading, in use, or not ClipFlow's to remove.
    """
    if profile not in MODELS:
        raise ValueError("Unknown model.")
    if (downloads.read(profile) or {}).get("state") == "running":
        raise ValueError("This model is downloading now. Wait until it finishes.")
    chosen = plan(profile)
    if chosen is None:
        raise ValueError("There is nothing to remove.")
    key, name, _ = MODELS[profile]
    if key is not None and chosen["kind"] == "forget":
        settings.save(key, "")
        return chosen
    if key is None or name is None:
        found = _hub(profile)
        extra = _separate_demucs() if profile == "demucs" else []
        _check_free([*(found[1] if found else ()), *extra])
        for path in extra:
            path.unlink()
        if found:
            found[0].execute()
            if found[2].exists():  # The Hub logs a failed deletion instead of raising.
                raise ValueError("Some files could not be removed. Close programs that use this model and try again.")
        return chosen
    files = _files(profile, model_directory(os.environ.get(key) or None, Path(".clipflow-models") / name))
    _check_free(files)
    for path in files:
        path.unlink()
    for folder in {path.parent for path in files}:
        if not any(folder.iterdir()):
            folder.rmdir()
    return chosen
