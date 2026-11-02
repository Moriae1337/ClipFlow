"""Atomic JSON publication and canonical serialization shared across features."""

import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def canonical_json_dumps(value: Any, *, ensure_ascii: bool = True) -> str:
    """Serialize value to compact canonical JSON with sorted keys and no NaN."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=ensure_ascii,
        allow_nan=False,
    )


def digest_json(value: Any, *, ensure_ascii: bool = True) -> str:
    """Compute sha256 hex digest of the canonical JSON representation of value."""
    return hashlib.sha256(canonical_json_dumps(value, ensure_ascii=ensure_ascii).encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, value, *, ensure_ascii: bool = True, overwrite: bool = True):
    """Replace JSON through a same-directory temporary file.

    :raises ValueError: For non-finite numbers; partial JSON is never published.
    :raises FileExistsError: If overwrite is disabled and the destination exists.
    :raises OSError: If publication fails; cleanup failures are logged separately.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".clipflow-json-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, indent=2, allow_nan=False, ensure_ascii=ensure_ascii)
        if overwrite:
            for attempt in range(4):
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError as error:
                    # Windows readers/scanners can briefly deny atomic replacement.
                    if getattr(error, "winerror", None) not in (5, 32) or attempt == 3:
                        raise
                    time.sleep(0.02 * (attempt + 1))
        else:
            os.link(temporary, path)
    finally:
        try:
            Path(temporary).unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Temporary JSON cleanup failed for %s: %s", temporary, error)
