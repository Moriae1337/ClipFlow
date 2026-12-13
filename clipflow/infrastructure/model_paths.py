"""Resolve optional local model directories without loading weights."""

import os
from pathlib import Path
from typing import Optional

from clipflow.infrastructure.data_paths import data_root


def model_directory(override: Optional[str], default: Path) -> Path:
    """Prefer the model override, shared store, data root, then the legacy directory."""
    if override is not None:
        return Path(override)
    shared = os.environ.get("CLIPFLOW_MODELS_DIR")
    if shared:
        return Path(shared) / default.name
    root = data_root()
    return root / "models" / default.name if root else default
