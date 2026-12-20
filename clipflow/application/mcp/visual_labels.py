"""Store validated visual labels independently of original files and sidecars."""

import sqlite3
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from clipflow.infrastructure.data_paths import library_root

Phrase = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48, pattern=r"^[^\p{C}]+$")
]


class Labels(BaseModel):
    """Keep visible facts separate from possible editing uses."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=100, pattern=r"^[^\p{C}]+$")
    description: str = Field(min_length=1, max_length=400, pattern=r"^[^\p{C}]+$")
    tags: list[Phrase] = Field(min_length=4, max_length=4)
    synonyms: list[Phrase] = Field(min_length=3, max_length=3)
    usage: list[Phrase] = Field(min_length=2, max_length=2)


class Submission(Labels):
    id: str = Field(pattern="^[0-9a-f]{16}$")


def database(ws):
    """Use the same personal store for the player and the MCP server."""
    root = library_root() or ws.root / ".clipflow-library"
    path = root / "visual-labels-v1.sqlite3"
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Redirected visual label store")
    return path


def digest(path: Path) -> str:
    value = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


@lru_cache(maxsize=32768)
def _cached(path, size, mtime, ctime, inode):
    return digest(path)


def fingerprint(path):
    s = path.stat()
    return _cached(path, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino)


def read(path):
    """Read an existing index without creating files while browsing."""
    if not path.is_file():
        return {}
    stamp = path.stat()
    return _snapshot(path, stamp.st_size, stamp.st_mtime_ns, stamp.st_ino)


@lru_cache(maxsize=2)
def _snapshot(path, size, modified, inode):
    """Reuse parsed labels between queries while the database stamp is unchanged."""
    records = {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for key, size, raw in db.execute("SELECT digest, size, payload FROM labels"):
            try:
                records[key] = (size, Labels.model_validate_json(raw))
            except ValueError:
                continue
    return records


def save(path, records):
    """Publish one validated batch transactionally."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS labels (digest TEXT PRIMARY KEY, size INTEGER, payload TEXT)")
        db.executemany("INSERT OR REPLACE INTO labels VALUES(?,?,?)", records)
    _snapshot.cache_clear()


def enrich(ws, found, visited):
    """Apply only matching labels, keeping explicit file metadata authoritative."""
    try:
        store = database(ws)
        if visited is not None:
            visited.add(store)
        records = read(store)
    except (OSError, ValueError, sqlite3.Error):
        return
    if not records:
        return
    sizes = {size for size, _ in records.values()}
    for path, row in found.items():
        if row["kind"] == "subtitle" or row.get("description") or row.get("tags"):
            continue
        if visited is not None:
            visited.add(path)
        try:
            if path.stat().st_size not in sizes:
                continue
            match = records.get(fingerprint(path))
        except OSError:
            continue
        if match:
            label = match[1]
            if row["title"] == path.stem:
                row["title"] = label.title
            row.setdefault("description", label.description)
            row["tags"] = list(
                dict.fromkeys([*row.get("tags", []), *label.tags, *label.synonyms, *label.usage])
            )
