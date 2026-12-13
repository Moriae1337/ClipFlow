"""Local audio/text retrieval with reusable, source-specific embeddings."""

import json
import os
import subprocess
from functools import lru_cache
from threading import Lock

import numpy as np

from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.infrastructure.model_paths import model_directory as resolve_model_directory
from clipflow.infrastructure.source_identity import source_signature
from clipflow.rendering.sfx import RATE, _decode

_LOCK = Lock()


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
    cache = ws.contained(ws.root / ".clipflow-cache" / "clap" / (key + ".json"))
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


def semantic_search(ws, query, rows, more, limit):
    """Compare a description with the first model window of each local recording."""
    folder = model_directory(ws)
    if not folder.is_dir():
        raise ValueError("Install a local snapshot in the configured CLAP directory first.")
    revision = _model_key(folder)
    import torch

    with _LOCK, torch.inference_mode():
        processor, model = _model(folder, revision)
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

        scored, skipped = [], []
        hits = 0
        for row in rows:
            path = ws.audio(row["path"])
            try:
                vec, hit = _embedding(ws, path, revision, len(text_vector), encode)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as exc:
                skipped.append(dict(path=row["path"], reason=type(exc).__name__))
                continue
            hits += hit
            scored.append(dict(**row, score=float(vec @ text_vector)))
        hybrid = bool(rows and "filename_match" in rows[0])
        scored.sort(key=lambda r: (not r.get("filename_match", False), -r["score"]))
        return dict(
            method="filename_then_semantic" if hybrid else "semantic",
            results=scored[:limit],
            matched=len(scored),
            truncated=more,
            skipped=skipped,
            cache_hits=hits,
            window_seconds=window / RATE,
            note="CLAP cosine similarity, not a probability. Use English descriptions and audition results.",
        )
