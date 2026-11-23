"""Optional offline sentence encoder; importing it never loads Torch or a model."""

import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock

from clipflow.catalog.settings import MODEL, REVISION

_LOAD_LOCK = Lock()
_LOADED: dict = {}


class LocalTextEncoder:
    """Encode English descriptions on CPU using a pinned, already cached model."""

    dimension = 384

    def __init__(self):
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
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            bundled = Path(getattr(sys, "_MEIPASS", "")) / "semantic-model"
            location = str(bundled) if getattr(sys, "frozen", False) and bundled.is_dir() else MODEL
            with _LOAD_LOCK:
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
