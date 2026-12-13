"""Prepare only the snapshots used by ClipFlow's existing Hub-backed models."""

import os
from pathlib import Path

from clipflow.catalog.settings import MODEL, REVISION
from clipflow.dialogue.constants import DEFAULT_ASR_MODEL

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
}


def _snapshot(profile: str, local_only: bool) -> Path:
    if profile == "whisper":
        from faster_whisper.utils import download_model

        return Path(download_model(DEFAULT_ASR_MODEL, local_files_only=local_only))

    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            cache_dir=os.getenv("SENTENCE_TRANSFORMERS_HOME"),
            allow_patterns=list(_FILES[profile]),
            local_files_only=local_only,
        )
    )


def prepare_model(profile: str, *, fetch: bool = False) -> dict:
    """Check required files locally before allowing an explicit Hub request."""
    if profile == "clap":
        from clipflow.application.clap_setup import prepare_clap

        return prepare_clap(fetch=fetch)
    if profile == "rife":
        from clipflow.application.rife_setup import prepare_rife

        return prepare_rife(fetch=fetch)
    if profile == "film":
        from clipflow.application.film_setup import prepare_film

        return prepare_film(fetch=fetch)
    files = _FILES[profile]
    for local_only in (True, False) if fetch else (True,):
        try:
            folder = _snapshot(profile, local_only)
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
