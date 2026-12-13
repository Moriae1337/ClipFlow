"""Resolve optional local model directories without loading weights."""

import os
from pathlib import Path
from typing import Optional


def model_directory(override: Optional[str], default: Path) -> Path:
    """Prefer the model override, then the shared store, then the legacy directory."""
    if override is not None:
        return Path(override)
    shared = os.environ.get("CLIPFLOW_MODELS_DIR")
    return Path(shared) / default.name if shared else default
