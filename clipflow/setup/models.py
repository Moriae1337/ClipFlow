"""Check, download and remove models; `python -m clipflow.setup.models <profile>` runs one download on its own."""

import os
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Optional

from clipflow.core.workspace import Workspace
from clipflow.setup import downloads, onnx_models, settings

_HUB_FILES = {
    "whisper": ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json", "vocabulary.json"),
    "semantic": (
        "model.safetensors",
        "config.json",
        "modules.json",
        "1_Pooling/config.json",
        "config_sentence_transformers.json",
        "sentence_bert_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    ),
    "semantic_onnx": ("onnx/model.onnx", "tokenizer.json"),  # Enough without sentence_transformers.
    # The safetensors copy the vocal separator loads; it never downloads by itself.
    "demucs": ("955717e8.safetensors", "htdemucs.yaml"),
}
# profile: (folder setting, what stops working without it); models in the Hub cache have no setting.
_REMOVABLE = {
    "whisper": (None, "Next time an edit needs speech, it waits for Whisper to download."),
    "clap": ("CLIPFLOW_CLAP_DIR", "The agent won't find sounds by description."),
    "bandit": ("CLIPFLOW_BANDIT_DIR", "The agent won't split sound into voice, music and effects."),
    "demucs": (None, "The agent won't clean up single voice lines."),
    "sam": ("CLIPFLOW_SAM_DIR", "The agent won't cut out people and objects."),
    "rife": ("CLIPFLOW_VFI_DIR", "Slow motion will use FILM, if you have it."),
    "film": ("CLIPFLOW_VFI_DIR", "Slow motion will use RIFE, if you have it."),
    "upscale_anime": ("CLIPFLOW_ENHANCEMENT_DIR", "Anime gets plain upscaling."),
    "upscale_general": ("CLIPFLOW_ENHANCEMENT_DIR", "Live action gets plain upscaling."),
    "upscale_realbasicvsr": ("CLIPFLOW_ENHANCEMENT_DIR", "Compressed video won't be cleaned up."),
    "semantic": (None, "Visual effect search will use keywords only."),
}


def model_snapshot(profile: str, local_only: bool) -> Path:
    """Return the folder of a Hugging Face Hub model, downloading it unless `local_only`.

    Raises:
        FileNotFoundError: The model is not in the local cache and `local_only` is set.
    """
    if profile == "whisper":
        from faster_whisper.utils import download_model

        from clipflow.sound.speech.transcripts import DEFAULT_ASR_MODEL

        return Path(download_model(DEFAULT_ASR_MODEL, local_files_only=local_only))

    from huggingface_hub import snapshot_download

    if profile == "demucs":  # The separator looks up the default revision, so record that one.
        return Path(snapshot_download("adefossez/HTDemucs", allow_patterns=list(_HUB_FILES[profile]),
                                      local_files_only=local_only))
    from clipflow.picture.overlays.encoder import MODEL, REVISION

    return Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            cache_dir=os.getenv("SENTENCE_TRANSFORMERS_HOME"),
            allow_patterns=list(_HUB_FILES[profile]),
            local_files_only=local_only,
        )
    )


def prepare_model(profile: str, *, fetch: bool = False, workspace: Optional[Workspace] = None) -> dict:
    """Check a model, or download its ONNX export unless PyTorch and its weights are already installed.

    Args:
        profile: Name of the model, such as `whisper` or `upscale_anime`.
        fetch: Download missing files.
        workspace: Project whose sound search model is meant, the current folder by default.

    Returns:
        A report with `status` (present, missing, invalid, invalid_path or error) and its details.
    """
    present = onnx_models.report(profile, workspace)
    if present:
        return present
    if fetch and profile in onnx_models.PROFILES and profile != "semantic":
        pytorch = find_spec("torch") is not None
        if pytorch:
            present = _prepare_weights(profile, fetch=False, workspace=workspace)
            if present["status"] == "present":
                return present
        if onnx_models.published() or not pytorch:
            return onnx_models.fetch(profile, workspace)
    return _prepare_weights(profile, fetch=fetch, workspace=workspace)


def _prepare_weights(profile: str, *, fetch: bool, workspace: Optional[Workspace] = None) -> dict:
    """Check the original weights, asking the Hub for missing files only when `fetch` is set."""
    if profile not in _HUB_FILES:
        from clipflow.setup.pytorch_models import prepare_weights

        return prepare_weights(profile, fetch=fetch, workspace=workspace)
    source = "semantic_onnx" if profile == "semantic" and find_spec("sentence_transformers") is None else profile
    files = _HUB_FILES[source]
    for local_only in (True, False) if fetch else (True,):
        try:
            folder = model_snapshot(source, local_only)
        except FileNotFoundError:
            if not local_only:
                raise
            missing = list(files)
        else:
            missing = [f for f in files if not (folder / f).is_file() or not (folder / f).stat().st_size]
            if not missing:
                return {
                    "profile": profile,
                    "status": "present",
                    "revision": folder.name,
                    "weight_bytes": (folder / files[0]).stat().st_size,
                    "cache_hit": local_only,
                }
    return {"profile": profile, "status": "missing", "missing_files": missing}


def model_report(profile: str, *, fetch: bool = False, workspace: Optional[Workspace] = None) -> dict:
    """Return the report of `prepare_model`, with exceptions reduced to a name that is safe to show."""
    try:
        return prepare_model(profile, fetch=fetch, workspace=workspace)
    except ImportError as exc:
        return {"status": "error", "extra": profile, "module": exc.name}
    except OSError as exc:
        return {"status": "error", "profile": profile, **downloads.failure(exc)}
    except Exception as exc:
        # Do not print request URLs or credentials from Hub exceptions.
        return {"status": "error", "profile": profile, "error": type(exc).__name__}


def _file_names(profile: str) -> list[str]:
    """Return every file a model may have in its folder, for both runtimes."""
    if profile == "clap":
        from clipflow.setup.pytorch_models import CLAP_FILES
        from clipflow.sound.search.clap import FILES as exports

        return [*CLAP_FILES, *exports]
    if profile in ("sam", "bandit"):
        from clipflow.setup.pytorch_models import FILES

        name = FILES[profile][1]
        if profile == "bandit":
            return [name, str(Path(name).with_suffix(".onnx"))]
        from clipflow.picture.segmentation.sam2_onnx import CONSTANTS, GRAPHS

        return [name, *(f"onnx_tiny_{size}/{file}" for size in (512, 1024)
                        for file in (*(f"{graph}.onnx" for graph in GRAPHS), CONSTANTS))]
    if profile.startswith("upscale_"):
        from clipflow.picture.rendering.enhance.models_onnx import files

        key = profile.removeprefix("upscale_")
        return [f"{key}.pth", *(path.name for path in files(key, Path()))]
    return dict(rife=["rife46.bin", "rife46.onnx"], film=["film.npz", "film.onnx"])[profile]


def _own_files(profile: str, folder: Path) -> list[Path]:
    return [path for name in _file_names(profile)
            if (path := folder / name).is_file() and not path.is_symlink()]


def _hub_copy(profile: str) -> Optional[tuple]:
    """Find a model in the Hub cache.

    Returns:
        The cache's own deletion plan, the files it covers and the folder, or `None` when absent.
    """
    try:
        from huggingface_hub import scan_cache_dir

        snapshot = model_snapshot(profile, True)
        cache = scan_cache_dir(snapshot.parents[2])
    except (ImportError, OSError, ValueError):
        return None
    files = {file.blob_path for repo in cache.repos for revision in repo.revisions
             if revision.commit_hash == snapshot.name for file in revision.files}
    return cache.delete_revisions(snapshot.name), files, snapshot


def _demucs_export(profile: str) -> list[Path]:
    """Return the Demucs file kept outside the Hub cache, or an empty list for other models."""
    if profile != "demucs":
        return []
    from clipflow.sound.separation.demucs import onnx_file

    path = onnx_file()
    return [path] if path.is_file() and not path.is_symlink() else []


def removal_plan(profile: str) -> Optional[dict]:
    """Describe what `remove_model` would do now.

    Returns:
        `kind` `delete` or `forget` (a folder the person chose keeps its files), `folders`, `size`
        in bytes, `shared` for caches other programs use, and `impact`. `None` when there is nothing
        ClipFlow may remove.
    """
    key, impact = _REMOVABLE[profile]
    if key is None:
        found, extra = _hub_copy(profile), _demucs_export(profile)
        if not found and not extra:
            return None
        folders = [str(found[2].parents[1])] if found else []
        size = (found[0].expected_freed_size if found else 0) + sum(path.stat().st_size for path in extra)
        return dict(kind="delete", folders=folders + [str(path) for path in extra], size=size, shared=True, impact=impact)
    folder = settings.model_folder(key).absolute()
    if folder != settings.model_folder(key, {**os.environ, key: ""}).absolute():
        if os.environ[key] != settings.load().get(key):
            return None  # Set outside ClipFlow's settings.
        return dict(kind="forget", folders=[str(folder)], size=0, shared=False, impact=impact)
    if profile == "clap" and folder.is_dir() and {path.name for path in folder.iterdir()} - set(_file_names(profile)):
        return None  # The folder holds something else too; an incomplete model there could not be replaced.
    files = _own_files(profile, folder)
    if not files:
        return None
    return dict(kind="delete", folders=list(dict.fromkeys(str(path.parent) for path in files)),
                size=sum(path.stat().st_size for path in files), shared=False, impact=impact)


def _check_free(files) -> None:
    """Fail before anything is deleted when another program holds a file open (Windows).

    Raises:
        ValueError: A file is in use.
    """
    for path in files:
        try:
            os.rename(path, path)
        except PermissionError:
            raise ValueError("Another program is using this model. Close it or wait, then try again.") from None


def remove_model(profile: str) -> dict:
    """Delete one model, or stop using a folder the person chose.

    Returns:
        The carried-out `removal_plan`.

    Raises:
        ValueError: The model is unknown, downloading, in use or not ClipFlow's to remove.
    """
    if profile not in _REMOVABLE:
        raise ValueError("Unknown model.")
    if (downloads.read(profile) or {}).get("state") == "running":
        raise ValueError("This model is downloading now. Wait until it finishes.")
    chosen = removal_plan(profile)
    if chosen is None:
        raise ValueError("There is nothing to remove.")
    key, _ = _REMOVABLE[profile]
    if key is None:
        _delete_hub_copy(profile)
    elif chosen["kind"] == "forget":
        settings.save(key, "")
    else:
        files = _own_files(profile, settings.model_folder(key))
        _check_free(files)
        for path in files:
            path.unlink()
        for folder in {path.parent for path in files}:
            if not any(folder.iterdir()):
                folder.rmdir()  # An empty folder would block the next download.
    return chosen


def _delete_hub_copy(profile: str) -> None:
    found, extra = _hub_copy(profile), _demucs_export(profile)
    _check_free([*(found[1] if found else ()), *extra])
    for path in extra:
        path.unlink()
    if found:
        found[0].execute()
        if found[2].exists():  # The Hub logs a failed deletion instead of raising.
            raise ValueError("Some files could not be removed. Close programs that use this model and try again.")


# Failures that often pass on a second try.
_RETRIED_STATUS = {408, 429, 500, 502, 503, 504}
_RETRIED_ERRORS = {"timeout", "connection failed", "DNS lookup failed", "incomplete", "IncompleteRead"}


def main(argv: Optional[list] = None) -> int:
    """Fetch one model and print its report as JSON.

    The player runs this in a detached process, so heavy libraries load outside it and the download
    outlives it. Progress goes to `clipflow.setup.downloads`.

    Args:
        argv: Name of the model, the command line by default.

    Returns:
        Exit code 0 when the model is present, otherwise 1.
    """
    import json
    import sys

    from clipflow.setup import api_keys

    settings.apply()
    api_keys.refresh()
    profile = (argv if argv is not None else sys.argv[1:])[0]
    downloads.begin(profile)
    report = {"status": "error", "error": "stopped"}
    try:
        for delay in (0, 1, 3):
            if delay:
                time.sleep(delay)
                downloads.progress(0, 0)
            report = model_report(profile, fetch=True)
            if report.get("http_status") not in _RETRIED_STATUS and report.get("error") not in _RETRIED_ERRORS:
                break
    finally:
        downloads.finish(report)
    if sys.stdout is not None:  # pythonw has no console.
        print(json.dumps(report), flush=True)
    return 0 if report.get("status") == "present" else 1


if __name__ == "__main__":
    raise SystemExit(main())
