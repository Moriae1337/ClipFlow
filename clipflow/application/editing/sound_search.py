"""Local audio/text retrieval with reusable, source-specific embeddings."""

import json
import os
from functools import lru_cache
from threading import Lock

import numpy as np

from clipflow.application.editing.sfx_retrieval import SoundIndex, retrieve
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.infrastructure.model_paths import model_directory as resolve_model_directory
from clipflow.infrastructure.source_identity import source_signature
from clipflow.rendering.sfx import RATE, _decode

_LOCK = Lock()
_INDEX = SoundIndex()


def model_directory(ws):
    """Resolve CLAP from server settings or the contained workspace default."""
    default = ws.root / ".clipflow-models" / "clap"
    folder = resolve_model_directory(os.environ.get("CLIPFLOW_CLAP_DIR") or None, default)
    if folder == default:
        return ws.contained(default)
    if not folder.is_absolute() or folder.resolve() != folder:
        raise ValueError("Use an absolute, direct CLAP directory without redirected paths.")
    return folder


def _model_key(folder):
    entries = sorted(folder.iterdir())
    if any(not p.resolve().is_relative_to(folder) for p in entries):
        raise ValueError("CLAP entries must stay inside the model directory.")
    files = [p for p in entries if p.suffix in {".json", ".bin", ".safetensors", ".txt"}]
    if not any(p.suffix in {".bin", ".safetensors"} for p in files):
        raise ValueError("Missing weights in the configured CLAP directory.")
    return digest_json([source_signature(p.resolve()) for p in files])


@lru_cache(maxsize=1)
def _model(folder, revision):
    """Reload when local snapshot metadata changes."""
    import torch
    from transformers import ClapModel, ClapProcessor

    processor = ClapProcessor.from_pretrained(str(folder), local_files_only=True)
    if processor.feature_extractor.sampling_rate != RATE:
        raise ValueError("Expected a 48 kHz CLAP processor.")
    model = ClapModel.from_pretrained(str(folder), local_files_only=True, weights_only=True)
    return processor, model.eval().to("cuda" if torch.cuda.is_available() else "cpu")


def _unit(x):
    vector = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(norm) or not norm:
        raise ValueError("Expected a finite nonzero CLAP embedding.")
    return vector / norm


def _embedding(ws, path, revision, dim, encode):
    sig = source_signature(path)
    key = digest_json([1, revision, sig, RATE])
    cache = ws.cache_path("clap", key + ".json")
    if cache.is_file():
        try:
            saved = json.loads(cache.read_bytes())
            if saved["key"] == key and len(saved["vector"]) == dim:
                return _unit(saved["vector"]), True
        except (ValueError, TypeError, KeyError, OSError):
            pass
    vector = _unit(encode(path))
    if len(vector) != dim or source_signature(path) != sig:
        raise ValueError("Inconsistent embedding or changed audio.")
    write_json_atomic(cache, dict(key=key, vector=vector.tolist()))
    return vector, False


def search_index(local, query, limit, refresh):
    """Encode a query and search the workspace's persistent CLAP index."""
    ws = local.workspace
    folder = model_directory(ws)
    if not folder.is_dir():
        raise ValueError(
            "CLAP is required for rank_sfx. Check CLIPFLOW_CLAP_DIR or run "
            "'clipflow models check clap' and 'clipflow models fetch clap'. "
            "Use search_sfx to browse without ranking."
        )
    revision = _model_key(folder)
    try:
        import torch
    except ImportError as exc:
        raise ValueError("Install the ClipFlow clap extra to use rank_sfx.") from exc

    with _LOCK, torch.inference_mode():
        try:
            processor, model = _model(folder, revision)
        except (ImportError, OSError, ValueError) as exc:
            raise ValueError(
                "Cannot load CLAP. Check the clap extra and run 'clipflow models check clap'."
            ) from exc
        window = processor.feature_extractor.nb_max_samples
        tokens = processor(
            text=[query],
            truncation=True,
            max_length=model.config.text_config.max_position_embeddings - 2,
            return_tensors="pt",
        ).to(model.device)
        text_vector = _unit(model.get_text_features(**tokens)[0].cpu().numpy())

        def encode(path):
            pcm = _decode(path, 0, window / RATE)[:window].mean(axis=1)
            inputs = processor(audio=[pcm], sampling_rate=RATE, return_tensors="pt").to(model.device)
            return model.get_audio_features(**inputs)[0].cpu().numpy()

        def embed(path):
            return _embedding(ws, path, revision, len(text_vector), encode)

        report = retrieve(_INDEX, local, (revision, RATE, window), text_vector, embed, query, limit, refresh)
        return dict(
            report,
            window_seconds=window / RATE,
            note=(
                "CLAP compares only the first window of each file. Later sounds can be missed. "
                "Scores are similarities, not probabilities. Audition before placement."
            ),
        )
