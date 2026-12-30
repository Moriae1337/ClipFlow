"""Give published videos identities that survive copying or moving their folder."""

import hashlib
import json
import os
import re
import stat
from functools import lru_cache
from pathlib import Path
from typing import Optional

from clipflow.core.files import digest_json, write_json_atomic

VERSIONS = ".versions.json"  # Lasting identities of the published files in a Live folder.


def _place(folder: Path) -> str:
    return os.path.normcase(str(folder.resolve()))


@lru_cache(maxsize=64)
def _ledger(path: Path, inode: int, size: int, modified: int) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        return {name: row for name, row in data.items()
                if re.fullmatch("/media/[a-f0-9]{64}", row["id"]) and re.fullmatch("[a-f0-9]{64}", row["key"])
                and isinstance(row["place"], str) and all(isinstance(row[field], int) for field in ("size", "modified", "published"))}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _versions(folder: Path) -> dict:
    path = folder / VERSIONS
    try:
        info = path.lstat()
    except OSError:
        return {}
    if not stat.S_ISREG(info.st_mode):
        return {}
    return _ledger(path, info.st_ino, info.st_size, info.st_mtime_ns)


def _kept(ledger: dict, folder: Path, name: str, info: os.stat_result) -> Optional[dict]:
    """Return a file's recorded identity, or None for a new or replaced file.

    A copied or moved folder gives its files new inodes and often new times, so there the name and size decide.
    """
    row = ledger.get(name)
    if not row or row["size"] != info.st_size:
        return None
    return row if row["modified"] == info.st_mtime_ns or row["place"] != _place(folder) else None


def revision_key(path: Path) -> str:
    """Identify a published file or its original without reading video bytes."""
    info = path.stat()
    row = _kept(_versions(path.parent), path.parent, path.name, info)
    if row:
        return row["key"]
    return digest_json([os.path.normcase(str(path.resolve())), info.st_ino, info.st_size, info.st_mtime_ns])


def identify(folder: Path, files: dict[Path, os.stat_result]) -> dict[Path, dict]:
    """Give published files lasting identities and record new ones in the folder.

    Notes, descriptions and sessions refer to these, so they survive copying or moving the whole folder.

    Returns:
        For each file its `id` (media URL), `key` and `published` time in nanoseconds.
    """
    ledger, place = _versions(folder), _place(folder)
    rows = {}
    for path, info in files.items():
        row = _kept(ledger, folder, path.name, info)
        if row is None:
            identity = f"{path.name}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
            row = dict(id="/media/" + hashlib.sha256(os.fsencode(identity)).hexdigest(), key=revision_key(path),
                       published=info.st_mtime_ns)
        rows[path] = dict(row, size=info.st_size, modified=info.st_mtime_ns, place=place)
    found = {path.name: row for path, row in rows.items()}
    if any(ledger.get(name) != row for name, row in found.items()):
        try:
            # Entries of files not seen now stay: a folder may be opened while it is still being copied.
            write_json_atomic(folder / VERSIONS, {**ledger, **found})
        except OSError:
            pass  # A read-only folder still plays; its files keep their identities while they stay in place.
    return rows


def link_snapshot(source: Path, snapshot: Path) -> None:
    """Associate later observations of this exact source with its newest snapshot."""
    write_json_atomic(snapshot.parent / f".origin-{revision_key(source)}.json", revision_key(snapshot))


def target(workspace, folder, reference):
    """Return the immutable preview key only when the exact input was published."""
    path = workspace.video(reference, allow_generated=True)
    key = revision_key(path)
    if path.parent != folder:
        alias = folder / f".origin-{key}.json"
        if not alias.is_file() or alias.is_symlink():
            return None
        key = json.loads(alias.read_text(encoding="utf8"))
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        return None
    return path, key
