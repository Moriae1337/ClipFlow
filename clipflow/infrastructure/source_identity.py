"""Stable source identity and JSON key material for retained analysis entries."""

import hashlib
import json
from pathlib import Path

_FINGERPRINT_BYTES = 65536


def _digest(value: object) -> str:
    """Hash sorted compact JSON using the existing cache-key encoding."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_signature(path: Path) -> str:
    """Hash absolute path, size/mtime and bounded head/tail file samples."""
    stat = path.stat()
    fingerprint = hashlib.sha256()
    fingerprint.update(str(path.resolve()).encode("utf-8"))
    fingerprint.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    with path.open("rb") as source:
        fingerprint.update(source.read(_FINGERPRINT_BYTES))
        if stat.st_size > _FINGERPRINT_BYTES:
            source.seek(max(0, stat.st_size - _FINGERPRINT_BYTES))
            fingerprint.update(source.read(_FINGERPRINT_BYTES))
    return fingerprint.hexdigest()


def source_signature(path: Path) -> str:
    """Fingerprint a source using the retained cache-key encoding."""
    return _source_signature(path)
