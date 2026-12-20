"""Resolve optional local model directories without loading weights."""

import os
from pathlib import Path
from typing import Mapping, Optional

from clipflow.infrastructure.data_paths import data_root


def model_directory(override: Optional[str], default: Path, environ: Optional[Mapping[str, str]] = None) -> Path:
    """Prefer the model override, shared store, data root, then the legacy directory.

    :param environ: Variables to read instead of the process environment.
    """
    if override is not None:
        return Path(override)
    shared = (os.environ if environ is None else environ).get("CLIPFLOW_MODELS_DIR")
    if shared:
        return Path(shared) / default.name
    root = data_root(environ)
    return root / "models" / default.name if root else default
