"""Read the optional local data root without creating directories."""

import os
from pathlib import Path
from typing import Optional


def data_root() -> Optional[Path]:
    """Return the configured absolute root or None when unset or empty."""
    value = os.environ.get("CLIPFLOW_DATA_DIR")
    if not value:
        return None
    root = Path(value)
    if not root.is_absolute():
        raise ValueError("CLIPFLOW_DATA_DIR must be an absolute path")
    return root
