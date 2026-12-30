"""Prepare only the snapshots used by ClipFlow's existing Hub-backed models."""

import os
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Optional

from clipflow.core.contracts.sound.speech import DEFAULT_ASR_MODEL
from clipflow.picture.effects.search.encoder import MODEL, REVISION
from clipflow.setup import exported

_FILES = {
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


def model_snapshot(profile: str, local_only: bool) -> Path:
    if profile == "whisper":
        from faster_whisper.utils import download_model

        return Path(download_model(DEFAULT_ASR_MODEL, local_files_only=local_only))

    from huggingface_hub import snapshot_download

    if profile == "demucs":  # The separator looks up the default revision, so record that one.
        return Path(snapshot_download("adefossez/HTDemucs", allow_patterns=list(_FILES[profile]),
                                      local_files_only=local_only))
    return Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            cache_dir=os.getenv("SENTENCE_TRANSFORMERS_HOME"),
            allow_patterns=list(_FILES[profile]),
            local_files_only=local_only,
        )
    )


def prepare_model(profile: str, *, fetch: bool = False, workspace=None) -> dict:
    """Check a model, or download its ONNX export unless PyTorch and its weights are already installed."""
    present = exported.report(profile, workspace)
    if present:
        return present
    if fetch and profile in exported.PROFILES and profile != "semantic":
        pytorch = find_spec("torch") is not None
        if pytorch:
            present = _prepare_pytorch(profile, fetch=False, workspace=workspace)
            if present["status"] == "present":
                return present
        if exported.published() or not pytorch:
            return exported.fetch(profile, workspace)
    return _prepare_pytorch(profile, fetch=fetch, workspace=workspace)


def _prepare_pytorch(profile: str, *, fetch: bool, workspace=None) -> dict:
    """Check required files locally before allowing an explicit Hub request."""
    if profile == "clap":
        from clipflow.setup.clap import prepare_clap

        return prepare_clap(fetch=fetch, workspace=workspace)
    if profile in ("rife", "film"):
        from clipflow.setup.weights import prepare_interpolation

        return prepare_interpolation(profile, fetch=fetch)
    if profile in ("sam", "bandit"):  # Player-only profiles; the MCP and CLI choices stay unchanged.
        from clipflow.setup.weights import prepare_file

        return prepare_file(profile, fetch=fetch)
    if profile.startswith("upscale_"):  # Player-only profiles for the super-resolution weights.
        from clipflow.picture.rendering.enhance.enhancement_models import (
            WEIGHTS,
            enhancement_installed,
            verified_weights,
        )
        from clipflow.setup.downloads import read_bounded

        key = profile.removeprefix("upscale_")
        report = {"profile": profile, "file": f"{key}.pth"}
        if enhancement_installed(key):
            return dict(report, status="present", weight_bytes=WEIGHTS[key][1], cache_hit=True)
        if not fetch:
            return dict(report, status="missing", missing_files=[f"{key}.pth"])
        try:
            verified_weights(key, fetch=True, read_response=read_bounded)
        except ValueError:
            return dict(report, status="error", error="checksum_mismatch")
        except OSError as exc:
            from clipflow.setup.downloads import failure

            return dict(report, status="error", **failure(exc))
        return dict(report, status="present", weight_bytes=WEIGHTS[key][1], cache_hit=False)
    source = "semantic_onnx" if profile == "semantic" and find_spec("sentence_transformers") is None else profile
    files = _FILES[source]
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


def model_report(profile: str, *, fetch: bool = False, workspace=None) -> dict:
    """Return the same sanitized result to CLI and MCP clients."""
    try:
        return prepare_model(profile, fetch=fetch, workspace=workspace)
    except ImportError as exc:
        return {"status": "error", "extra": profile, "module": exc.name}
    except OSError as exc:
        from clipflow.setup.downloads import failure

        return {"status": "error", "profile": profile, **failure(exc)}
    except Exception as exc:
        # Do not print request URLs or credentials from Hub exceptions.
        return {"status": "error", "profile": profile, "error": type(exc).__name__}


def main(argv: Optional[list] = None) -> int:
    """Fetch one profile and print its report as JSON; the player runs this in a detached process.

    Heavy libraries such as torch load outside the player, and the download keeps going when the player
    closes; progress goes to `clipflow.setup.downloads`.
    """
    import json
    import sys

    from clipflow.setup import api_keys, settings
    from clipflow.setup import downloads as download_status

    settings.apply()
    api_keys.apply()
    profile = (argv if argv is not None else sys.argv[1:])[0]
    download_status.begin(profile)
    report = {"status": "error", "error": "stopped"}
    try:
        for delay in (0, 1, 3):
            if delay:
                time.sleep(delay)
                download_status.progress(0, 0)
            report = model_report(profile, fetch=True)
            transient = report.get("http_status") in (408, 429, 500, 502, 503, 504)
            if not transient and report.get("error") not in (
                "timeout", "connection failed", "DNS lookup failed", "incomplete", "IncompleteRead"
            ):
                break
    finally:
        download_status.finish(report)
    if sys.stdout is not None:  # pythonw has no console.
        print(json.dumps(report), flush=True)
    return 0 if report.get("status") == "present" else 1


if __name__ == "__main__":
    raise SystemExit(main())
