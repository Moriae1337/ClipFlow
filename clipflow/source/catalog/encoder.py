"""Optional offline sentence encoder; importing it never loads Torch or a model."""

import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional

from clipflow.core.hardware import MODEL_BUILD
from clipflow.core.onnx_runtime import OnnxModel

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


_LOADED: dict = {}


def exported_files() -> Optional[tuple[Path, Path]]:
    """Return the model and tokenizer of the official ONNX export from the bundle or the Hub cache."""
    bundled = Path(getattr(sys, "_MEIPASS", "")) / "semantic-model"
    if getattr(sys, "frozen", False) and bundled.is_dir():
        files = bundled / "onnx" / "model.onnx", bundled / "tokenizer.json"
        return files if all(path.is_file() for path in files) else None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    found = [try_to_load_from_cache(MODEL, name, cache_dir=os.getenv("SENTENCE_TRANSFORMERS_HOME"), revision=REVISION)
             for name in ("onnx/model.onnx", "tokenizer.json")]
    model, tokenizer = (Path(path) if isinstance(path, str) else None for path in found)
    return (model, tokenizer) if model and tokenizer else None


class _ExportedEncoder:
    """Mean-pooled, normalized sentence vectors from ONNX Runtime."""

    def __init__(self, model: Path, tokenizer: Path):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=256)
        # More threads wait for the slow cores of mixed processors: 171 ms instead of 95 ms for 32 sentences.
        self.model = OnnxModel(model, device="cpu", threads=min(4, os.cpu_count() or 1))

    def encode(self, texts: list[str]):
        import numpy as np

        vectors = []
        for first in range(0, len(texts), 32):
            found = self.tokenizer.encode_batch(texts[first : first + 32])
            tokens = np.array([item.ids for item in found], np.int64)
            mask = np.array([item.attention_mask for item in found], np.int64)
            hidden = self.model.run({"input_ids": tokens, "attention_mask": mask,
                                     "token_type_ids": np.zeros_like(tokens)})[0]
            total = (hidden * mask[..., None]).sum(axis=1)
            vectors.append(total / np.linalg.norm(total, axis=1, keepdims=True))  # The norm cancels the token count.
        return np.concatenate(vectors).astype(np.float32) if vectors else np.zeros((0, 384), np.float32)


class LocalTextEncoder:
    """Encode English descriptions on CPU using a pinned, already cached model."""

    dimension = 384

    def __init__(self):
        self._files = exported_files()
        if self._files is not None:
            self.identity = {
                "model": MODEL,
                "revision": REVISION,
                "dimension": self.dimension,
                "runtime": "onnxruntime",
                "device": "cpu",
                "pooling": "mean",
                "normalize": True,
                "max_length": 256,
            }
            return
        try:
            runtime = version("sentence-transformers")
        except PackageNotFoundError as error:
            raise ValueError("Local semantic search requires the optional semantic extra") from error
        self.identity = {
            "model": MODEL,
            "revision": REVISION,
            "dimension": self.dimension,
            "runtime": runtime,
            "transformers": version("transformers"),
            "torch": version("torch"),
            "device": "cpu",
            "pooling": "mean",
            "normalize": True,
            "max_length": 256,
        }
        self._model = None

    def encode(self, texts):
        """Load local weights once and return normalized vectors without network access."""
        if self._files is not None:
            with MODEL_BUILD:
                if self._files not in _LOADED:
                    _LOADED[self._files] = _ExportedEncoder(*self._files)
            single = isinstance(texts, str)
            vectors = _LOADED[self._files].encode([texts] if single else list(texts))
            return vectors[0] if single else vectors
        if self._model is None:
            bundled = Path(getattr(sys, "_MEIPASS", "")) / "semantic-model"
            location = str(bundled) if getattr(sys, "frozen", False) and bundled.is_dir() else MODEL
            # The lock also covers the import: loading Transformers from two threads at once fails.
            with MODEL_BUILD:
                from sentence_transformers import SentenceTransformer

                # Two song chapters loading at once broke Torch ("Cannot copy out of meta tensor");
                # one shared copy also skips a reload per chapter.
                model = _LOADED.get(location)
                if model is None:
                    model = SentenceTransformer(
                        location, revision=REVISION, device="cpu", local_files_only=True, trust_remote_code=False
                    )
                    model.max_seq_length = 256
                    _LOADED[location] = model
            self._model = model
        return self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
