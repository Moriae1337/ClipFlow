"""Resolve the sound folders one request can search and join their credit sheets."""

import csv
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path, PurePosixPath

from clipflow.core import project_folder
from clipflow.core.files import source_signature
from clipflow.core.workspace import (
    AUDIO_SUFFIXES,
    SHARED_SFX,
    Workspace,
    shared_sfx_path,
    shared_sfx_root,
)

_LOG = logging.getLogger(__name__)
# Words of a query that say nothing about a sound.
_COMMON_WORDS = frozenset("the and with from for that are two sound sounds then".split())


def _scan_error(error: OSError) -> None:
    """Prevent an incomplete scan from removing valid index entries."""
    raise error


def default_libraries(ws: Workspace) -> list["LocalSFX"]:
    """Return the project's own sound folder first, then the shared library.

    Raises:
        ValueError: Neither exists.
    """
    local, prefix = project_folder.local_media(ws.root, "sfx")
    folders = ([prefix] if local.is_dir() else []) + ([SHARED_SFX] if shared_sfx_root() else [])
    if not folders:
        raise ValueError("No sound library yet. Set a global folder or a project folder in the Live player's Settings.")
    return [LocalSFX(ws, [folder]) for folder in folders]


def sound_signature(ws: Workspace, path: str) -> str:
    """Fingerprint one listed sound.

    A shared sound is known by its portable path, so it stays the same when the library folder moves.
    """
    return source_signature(ws.sound_effect(path), path if path.startswith(SHARED_SFX + "/") else None)


class LocalSFX:
    """Resolve and scan local sound folders for indexing."""

    def __init__(self, workspace: Workspace, folders: list[str]) -> None:
        self.workspace = workspace
        self.folders = folders

    def roots(self) -> list[tuple[str, Path, Path]]:
        """Resolve the selected folders again, since the user may move the shared library.

        Returns:
            `(prefix, root, folder)` rows; `prefix` is empty for workspace folders.

        Raises:
            ValueError: No folder is selected or one does not exist.
        """
        if not self.folders or any(not name.strip() for name in self.folders):
            raise ValueError("Select at least one sound folder")
        roots = set()
        for name in self.folders:
            prefix = ""
            if name == SHARED_SFX or name.startswith(SHARED_SFX + "/"):
                prefix = SHARED_SFX
                root, folder = shared_sfx_path(name)
            elif name.startswith(project_folder.PREFIX):
                prefix = name.partition("/")[0]
                root, folder = project_folder.resolve(name)
            else:
                root = self.workspace.root
                folder = self.workspace.contained(root / name)
            if not folder.is_dir():
                raise ValueError(f"Sound folder not found: {name}")
            roots.add((prefix, root, folder))
        return sorted(roots)

    def paths(self) -> list[str]:
        """Collect unique portable sound paths in stable order."""
        matches = set()
        for prefix, root, folder in self.roots():
            for base, dirs, files in os.walk(folder, onerror=_scan_error):
                parent = Path(base)
                dirs[:] = [d for d in dirs if (parent / d).resolve() == parent / d]
                for filename in files:
                    path = parent / filename
                    if path.suffix.lower() not in AUDIO_SUFFIXES or path.is_symlink() or not path.is_file():
                        continue
                    if prefix:
                        if path.resolve() == path:
                            matches.add(f"{prefix}/{path.relative_to(root).as_posix()}")
                    else:
                        matches.add(self.workspace.audio(str(path)).relative_to(root).as_posix())
        return sorted(matches, key=lambda p: (p.casefold(), p))

    def inventory(self) -> str:
        """Fingerprint the names, sizes and times of all sounds without opening them."""
        found = sha256()
        pending = [folder for _, _, folder in self.roots()]
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in sorted(entries, key=lambda item: item.name):
                    info = entry.stat(follow_symlinks=False)
                    # Links, junctions included, lead outside the library.
                    if entry.is_symlink() or getattr(info, "st_reparse_tag", 0) & 0x20000000:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
                    elif Path(entry.name).suffix.lower() in AUDIO_SUFFIXES:
                        found.update(f"{entry.path}\0{info.st_size}:{info.st_mtime_ns}\0".encode("utf-8", "surrogatepass"))
        return found.hexdigest()


def normalize(text: str) -> str:
    """Compare complete tags across case, punctuation and label separators."""
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


@dataclass(frozen=True)
class Credit:
    """Search words and original fields from one row of a credit sheet."""

    tags: frozenset[str]
    words: frozenset[str]
    fields: dict


@lru_cache(maxsize=8)
def _sheet(path: Path, stamp: tuple[int, int, int]) -> dict[str, Credit | None]:
    """Read a consistent version and discard ambiguous duplicate paths."""
    records: dict[str, Credit | None] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            key = (row.get("path") or "").replace("\\", "/")
            if not key or any(p in ("", ".", "..") or ":" in p for p in key.split("/")):
                continue
            if key in records:
                records[key] = None
                continue
            tags = frozenset(
                term
                for field, sep in (("keywords", ";"), ("tags", ";"), ("labels", ","))
                for tag in (row.get(field) or "").split(sep)
                if (term := normalize(tag))
            )
            description = " ".join(
                row.get(k) or "" for k in ("title", *(f"caption_{i}" for i in range(1, 6)))
            )
            fields = {k: row[k] for k in ("sound_id", "author", "license", "link") if row.get(k)}
            records[key] = Credit(tags, frozenset(normalize(description).split()), fields)
    if _stamp(path) != stamp:
        raise OSError("Credits changed while reading")
    return records


def _stamp(path: Path) -> tuple[int, int, int]:
    """Return the numbers that change when a credit sheet is edited."""
    st = path.stat()
    return st.st_mtime_ns, st.st_size, st.st_ino


@lru_cache(maxsize=4)
def _groups(paths: tuple[str, ...]) -> dict[PurePosixPath, list[tuple[int, str]]]:
    """List, for every parent folder, the sounds below it and their paths relative to it."""
    groups: dict[PurePosixPath, list[tuple[int, str]]] = {}
    for index, reference in enumerate(paths):
        path = PurePosixPath(reference)
        for parent in path.parents:
            if not parent.parts:
                break
            groups.setdefault(parent, []).append((index, path.relative_to(parent).as_posix()))
    return groups


def credits(local: LocalSFX, paths: tuple[str, ...]) -> dict[int, Credit]:
    """Use the nearest matching sheet within the authorized library or project folder.

    Returns:
        Credits by position in `paths`; sounds without one are left out.
    """
    result = {}
    roots = local.roots()
    for parent, candidates in sorted(_groups(paths).items(), key=lambda pair: len(pair[0].parts)):
        shared = parent.parts[0] if ":" in parent.parts[0] else ""
        for prefix, root, folder in roots:
            if shared != prefix:
                continue
            directory = root.joinpath(*parent.parts[int(bool(shared)) :])
            if not directory.is_relative_to(root if shared else folder):
                continue
            sheet = directory / "CREDITS.csv"
            try:
                if not sheet.is_file() or sheet.resolve() != sheet:
                    continue
                data = _sheet(sheet, _stamp(sheet))
            except (OSError, UnicodeError, csv.Error) as exc:
                _LOG.warning("Cannot read SFX credits in %s: %s", parent, exc)
                continue
            for index, key in candidates:
                if entry := data.get(key):
                    result[index] = entry
            break
    return result


def evidence(records: Mapping[int, Credit], query: str, tags: list[str] | None) -> dict[int, tuple[list[str], list[str]]]:
    """Find exact tag phrases and descriptive words of a query across the complete snapshot.

    Args:
        tags: Tags that a sound must all carry.

    Returns:
        Matched tags and shared description words by position, only for sounds that match.
    """
    phrase = " " + normalize(query) + " "
    words = {w for w in phrase.split() if len(w) >= 3} - _COMMON_WORDS
    required = {normalize(tag) for tag in tags or ()}
    hits = {}
    for i, item in records.items():
        if not required <= item.tags:
            continue
        matched = sorted(
            t
            for t in item.tags
            if f" {t} " in phrase and (words.intersection(t.split()) or t == phrase.strip())
        )
        overlap = sorted(words & item.words)
        if required or matched or overlap:
            hits[i] = (matched, overlap)
    return hits
