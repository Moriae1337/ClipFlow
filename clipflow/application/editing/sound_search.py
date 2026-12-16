"""Local audio/text retrieval with reusable, source-specific embeddings."""

import json
import os
from functools import lru_cache
from threading import Lock, Timer, current_thread

import numpy as np

from clipflow.application.editing.sfx_background import BackgroundIndex
from clipflow.application.editing.sfx_windows import SHORT, analyse
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.infrastructure.model_paths import model_directory as resolve_model_directory
from clipflow.infrastructure.source_identity import source_signature
from clipflow.rendering.sfx import RATE

_LOCK = Lock()
_SERVICES = Lock()
_expiry = None


def _release_idle_model():
    """Drop text-search weights after the last query in a burst."""
    import torch

    with _LOCK:
        if _expiry is current_thread():
            _model.cache_clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _schedule_release():
    global _expiry
    if _expiry is not None:
        _expiry.cancel()
    _expiry = Timer(30, _release_idle_model)
    _expiry.daemon = True
    _expiry.start()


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


def _embedding(ws, path, revision, dim, encode, *, signature=None):
    sig = signature if signature is not None else source_signature(path)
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


class ClapBackend:
    """Share one local model, releasing the inference lock between audio batches."""

    def __init__(self, ws):
        self.ws = ws
        self.folder = model_directory(ws)
        if not self.folder.is_dir():
            raise ValueError(
                "CLAP is required for rank_sfx. Check CLIPFLOW_CLAP_DIR or run "
                "'clipflow models check clap' and 'clipflow models fetch clap'. "
                "Use search_sfx to browse without ranking."
            )
        self.revision = _model_key(self.folder)
        try:
            config = json.loads((self.folder / "config.json").read_bytes())
            self.dim = int(config.get("projection_dim", 512))
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            raise ValueError("Invalid CLAP configuration. Run 'clipflow models check clap'.") from exc
        if not 0 < self.dim <= 65536:
            raise ValueError("Invalid CLAP projection dimension.")

    def current(self):
        return model_directory(self.ws) == self.folder and _model_key(self.folder) == self.revision

    def _encode(self, *, audio=None, query=None):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install the ClipFlow clap extra to use rank_sfx.") from exc
        with _LOCK, torch.inference_mode():
            try:
                processor, model = _model(self.folder, self.revision)
            except (ImportError, OSError, ValueError) as exc:
                raise RuntimeError(
                    "Cannot load CLAP. Check the clap extra and 'clipflow models check clap'."
                ) from exc
            if processor.feature_extractor.nb_max_samples != SHORT:
                raise RuntimeError("Timed SFX search requires a 10-second CLAP processor.")
            if query is not None:
                if self.ws.detached_sfx:
                    _schedule_release()
                tokens = processor(
                    text=[query],
                    truncation=True,
                    max_length=model.config.text_config.max_position_embeddings - 2,
                    return_tensors="pt",
                ).to(model.device)
                output = model.get_text_features(**tokens)
            else:
                inputs = processor(audio=audio, sampling_rate=RATE, return_tensors="pt").to(model.device)
                output = model.get_audio_features(**inputs)
            if output.shape[-1] != self.dim:
                raise RuntimeError("CLAP output dimension differs from the model configuration.")
            return np.stack([_unit(x) for x in output.cpu().numpy()])

    def text(self, query):
        return self._encode(query=query)[0]

    def audio(self, path, check):
        # Bind cached vectors to the bytes before decoding, even if the source changes mid-read.
        signature = source_signature(path)

        def short(pcm):
            return _embedding(
                self.ws,
                path,
                self.revision,
                self.dim,
                lambda _: self._encode(audio=[pcm])[0],
                signature=signature,
            )

        return analyse(path, lambda batch: self._encode(audio=batch), check, short)


def service(ws):
    """Create one lazy index worker per workspace session."""
    with _SERVICES:
        if getattr(ws, "_sfx_service", None) is None:
            ws._sfx_service = BackgroundIndex(ws)
        return ws._sfx_service


def search_index(local, query, limit, refresh, tags=None):
    """Start indexing if necessary and rank the files already available."""
    ws = local.workspace
    return service(ws).search(local, ClapBackend(ws), query, limit, refresh, tags)
