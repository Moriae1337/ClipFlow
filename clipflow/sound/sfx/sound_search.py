"""Local audio/text retrieval with reusable, source-specific embeddings."""

import json
import logging
import os
import sys
from functools import lru_cache
from threading import Lock, Thread, Timer, current_thread

import numpy as np

from clipflow.core.files import digest_json, direct, source_signature, write_json_atomic
from clipflow.core.hardware import MODEL_BUILD, available_memory
from clipflow.core.onnx_runtime import prefer_pytorch
from clipflow.core.paths import model_directory as resolve_model_directory
from clipflow.sound.mix.accents import RATE
from clipflow.sound.sfx.indexing.background import BackgroundIndex
from clipflow.sound.sfx.indexing.clap_audio import FILES, SHORT, ClapOnnx, analyse
from clipflow.sound.sfx.registry import default_libraries

logger = logging.getLogger(__name__)
_LOCK = Lock()
_SERVICES = Lock()
_expiry = None
_warmed = False
_WARM_MEMORY = 3 * 1024**3  # The libraries and model take about 1.2 GB.


def _release_idle_model():
    """Drop text-search weights after the last query in a burst."""
    with _LOCK:
        if _expiry is current_thread():
            _model.cache_clear()
            _exported.cache_clear()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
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
    return direct(folder)


def _model_key(folder):
    entries = sorted(folder.iterdir())
    if any(not p.resolve().is_relative_to(folder) for p in entries):
        raise ValueError("CLAP entries must stay inside the model directory.")
    files = [p for p in entries if p.suffix in {".json", ".bin", ".safetensors", ".txt"}]
    if not any(p.suffix in {".bin", ".safetensors"} for p in files):
        # Beside PyTorch weights an export gives the same vectors, so it keeps their key and cached embeddings.
        files += [p for p in entries if p.suffix == ".onnx"]
    if not any(p.suffix in {".bin", ".safetensors", ".onnx"} for p in files):
        raise ValueError("Missing weights in the configured CLAP directory.")
    return digest_json([source_signature(p.resolve(), p.name) for p in files])


@lru_cache(maxsize=1)
def _model(folder, revision):
    """Reload when local snapshot metadata changes."""
    with MODEL_BUILD:
        import torch
        from transformers import ClapModel, ClapProcessor

        processor = ClapProcessor.from_pretrained(str(folder), local_files_only=True)
        if processor.feature_extractor.sampling_rate != RATE:
            raise ValueError("Expected a 48 kHz CLAP processor.")
        model = ClapModel.from_pretrained(str(folder), local_files_only=True, weights_only=True)
    return processor, model.eval().to("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def _exported(folder, revision):
    """Return the ONNX model of this folder, or `None` when a file is missing or PyTorch is faster."""
    if not all((folder / name).is_file() for name in FILES) or prefer_pytorch(folder / "pytorch_model.bin"):
        return None
    return ClapOnnx(folder)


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
                "CLAP is required for rank_sfx. Check CLIPFLOW_CLAP_DIR or download CLAP "
                "in the Live player's Settings. "
                "Use search_sfx to browse without ranking."
            )
        self.revision = _model_key(self.folder)
        try:
            config = json.loads((self.folder / "config.json").read_bytes())
            self.dim = int(config.get("projection_dim", 512))
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            raise ValueError("Invalid CLAP configuration. Check CLAP in the Live player's Settings.") from exc
        if not 0 < self.dim <= 65536:
            raise ValueError("Invalid CLAP projection dimension.")

    def current(self):
        return model_directory(self.ws) == self.folder and _model_key(self.folder) == self.revision

    def _encode(self, *, audio=None, query=None):
        # The lock also covers the imports: loading Transformers from two threads at once fails.
        with _LOCK:
            exported = _exported(self.folder, self.revision)
            if exported is not None:
                if query is not None and self.ws.detached_sfx:
                    _schedule_release()
                output = exported.audio(audio) if query is None else exported.text(query)
                if output.shape[-1] != self.dim:
                    raise RuntimeError("CLAP output dimension differs from the model configuration.")
                return np.stack([_unit(x) for x in output])
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("Download CLAP in the Live player's Settings, or install the clap extra.") from exc
            with torch.inference_mode():
                try:
                    processor, model = _model(self.folder, self.revision)
                except (ImportError, OSError, ValueError) as exc:
                    raise RuntimeError(
                        "Cannot load CLAP. Check the clap extra and CLAP in the Live player's Settings."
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
                output = getattr(output, "pooler_output", output)  # Transformers 5 wraps the vectors.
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
        if ws.sfx_index is None:
            ws.sfx_index = BackgroundIndex(ws)
        return ws.sfx_index


def _prepare_indexes(ws, backend):
    """Use search semantics so preparation respects paused, stopped and failed jobs."""
    try:
        libraries = default_libraries(ws)
    except ValueError:
        return
    for local in libraries:
        try:
            service(ws).control(local, backend, "search")
        except Exception:
            logger.info("Could not prepare a sound library.", exc_info=True)


def warm_up(ws):
    """Prepare default indexes and the text model once in the background when memory allows."""
    global _warmed
    with _SERVICES:
        if _warmed:
            return
        _warmed = True

    def load():
        try:
            free = available_memory()
            if free is not None and free < _WARM_MEMORY:
                logger.info("Sound search loads at the first search: %.1f GB of memory is free.", free / 1024**3)
            elif model_directory(ws).is_dir():
                backend = ClapBackend(ws)
                if ws.detached_sfx:
                    _prepare_indexes(ws, backend)
                backend.text("impact")
                logger.info("Sound search is ready.")
        except Exception:
            logger.info("Sound search was not prepared in advance.", exc_info=True)

    Thread(target=load, name="sfx-warm-up", daemon=True).start()


def ready_paths(local, query, limit):
    """Rank only the sounds indexed so far, without starting or refreshing an index."""
    from clipflow.sound.sfx.indexing.background import index_scope
    from clipflow.sound.sfx.indexing.index_store import open_index
    from clipflow.sound.sfx.indexing.retrieval import hybrid_top, load_snapshot
    from clipflow.sound.sfx.metadata import credits

    backend = ClapBackend(local.workspace)
    with open_index(local.workspace) as db:
        snapshot, _ = load_snapshot(db, index_scope(local, backend)[0], backend.dim)
    if not snapshot.paths:
        return []
    ranked = hybrid_top(snapshot, backend.text(query), query, limit, credits(local, snapshot.paths))
    return [row["path"] for row, _ in ranked]


def search_index(local, query, limit, refresh, tags=None):
    """Start indexing if necessary and rank the files already available."""
    ws = local.workspace
    return service(ws).search(local, ClapBackend(ws), query, limit, refresh, tags)
