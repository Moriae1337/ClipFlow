"""Join local credit sheets to indexed recordings without changing audio fingerprints."""

import csv
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

_LOG = logging.getLogger(__name__)


def normalize(text):
    """Compare complete tags across case, punctuation and label separators."""
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


@dataclass(frozen=True)
class Credit:
    """Search words and original fields from one row of a credit sheet."""

    tags: frozenset[str]
    words: frozenset[str]
    fields: dict


@lru_cache(maxsize=8)
def _sheet(path, stamp):
    """Read a consistent version and discard ambiguous duplicate paths."""
    records = {}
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


def _stamp(path):
    st = path.stat()
    return st.st_mtime_ns, st.st_size, st.st_ino


@lru_cache(maxsize=4)
def _groups(paths):
    groups = {}
    for index, reference in enumerate(paths):
        path = PurePosixPath(reference)
        for parent in path.parents:
            if not parent.parts:
                break
            groups.setdefault(parent, []).append((index, path.relative_to(parent).as_posix()))
    return groups


def credits(local, paths):
    """Use the nearest matching sheet within the authorized library or project folder."""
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


def evidence(records, query, tags):
    """Score exact tag phrases and descriptive words across the complete snapshot."""
    phrase = " " + normalize(query) + " "
    words = {w for w in phrase.split() if len(w) >= 3} - {
        "the",
        "and",
        "with",
        "from",
        "for",
        "that",
        "are",
        "two",
        "sound",
        "sounds",
        "then",
    }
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
