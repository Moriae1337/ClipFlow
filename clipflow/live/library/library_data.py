"""List local assets for the review player and find them by meaning."""

import os
import re
from concurrent.futures import Executor
from pathlib import Path
from threading import RLock
from typing import Any, Sequence, cast

from clipflow.core import project_folder
from clipflow.core.files import direct
from clipflow.core.paths import asset_directory, library_root

SHOWN = 24  # Weaker matches only add noise.
MAX_RECORDINGS = 20000
AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aif", ".aiff"}
LIMIT = 300  # Rows on one page.

# The sources each tab joins, with their names in its filter.
BROWSE = {
    # Renders of an edit stay in its own folders. A graphic the user saved is an overlay.
    "visual": {"effects": "Effects", "overlays": "Overlays"},
    "audio": {"sounds": "Sounds", "audio_effects": "Audio Effects"},
}
CATEGORIES = tuple(source for tab in BROWSE.values() for source in tab)
AUDIO_EFFECT_GROUP = BROWSE["audio"]["audio_effects"]
PICTURED = ("overlays",)  # Sources whose rows show a small picture.
MINE = "Mine"  # A filter over every type: what was saved here or in the personal library.


def _on_cpu() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Video memory stays free for the agent and its renders.


def rank(base: Path, category: str, query: str) -> list[str]:
    """Return ids or references of the closest matches, best first.

    Raises:
        ValueError: When sound search is not set up.
    """
    from clipflow.core.workspace import Workspace

    workspace = Workspace(base)
    if category == "audio":
        from clipflow.sound.search.search import ready_sounds

        return ready_sounds(workspace, query)
    from clipflow.picture.overlays.catalog import catalog

    return [item["id"] for item in catalog(workspace, query, images=False, limit=SHOWN)["items"]]


class Meaning:
    """Keep the models loaded between searches; closing frees their memory."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.pool: Executor | None = None

    def search(self, category: str, query: str) -> list[str]:
        """Return ids or references of the closest matches; see `rank`."""
        if self.pool is None:
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context

            self.pool = ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=_on_cpu)
        try:
            return self.pool.submit(rank, self.base, category, query).result(timeout=120)
        except (RuntimeError, TimeoutError):
            self.close()  # A stopped helper is replaced by the next search.
            raise

    def close(self) -> None:
        """Stop the helper process and free its models."""
        pool, self.pool = self.pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


def _browser_row(source: str, group: str, row: dict) -> dict:
    return dict(row, source=source, group=group)


def _recordings(root: Path) -> list[tuple[str, str, str]]:
    """Find sound files as `(path, folder inside root, name)`.

    Plain text instead of `Path`: a library holds thousands of files, and building the objects froze the window.
    """
    found: list[tuple[str, str, str]] = []
    for parent, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        inside = parent[len(str(root)):].strip(os.sep).replace(os.sep, "/")
        prefix = os.path.join(parent, "")
        for name in files:
            stem, _, ext = name.rpartition(".")
            if stem.strip(".") and "." + ext.lower() in AUDIO:
                found.append((prefix + name, inside, name))
                if len(found) >= MAX_RECORDINGS:
                    return found
    return found


def _effect_stamp(base: Path) -> tuple:
    """Watch the directories that receive saved Python effects."""
    folders = [base / ".clipflow-library/vfx/custom"]
    shared = library_root()
    if shared:
        folders.append(shared / "effects/vfx/custom")

    def modified(path):
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    return tuple((str(path), modified(path)) for path in folders)


def effect_sources() -> tuple[Any, type]:
    """Import the basic effects and the catalog of saved ones, which takes a moment the first time."""
    from clipflow.picture.effects import basic
    from clipflow.picture.effects.custom_library import CustomVFXLibrary

    return basic, CustomVFXLibrary


def _effects(base: Path) -> list[dict]:
    """List the basic effects and what the user saved, without importing any saved Python."""
    basic, library = effect_sources()
    rows = []
    for name in basic.EXAMPLES:
        about = (getattr(basic, name).__doc__ or "").partition("\n")[0]
        rows.append(dict(
            key="fx:" + name, reference=f"clipflow.fx.{name}", title=name.replace("_", " "), meta="basic",
            kind="effect", path="", description=about, tags=[], slug=name, scope=None))
    for key, row in library(base).effects()[0].items():
        rows.append(dict(
            key=key, title=row["name"], meta=f"{row['scope']}  /  Python", kind="python", path="",
            description=row["description"], tags=row["tags"], slug=row["slug"], scope=row["scope"]))
    return rows


def _overlays(base: Path, visited: set[Path]) -> list[dict]:
    from clipflow.core.workspace import Workspace
    from clipflow.picture.overlays.files import entries

    ws = Workspace(base)
    rows = []
    for row in entries(ws, visited=visited):
        ref = row["path"]
        try:
            path = ws.visual_asset(ref)
        except (OSError, ValueError):
            continue
        rows.append(dict(row, key=row["asset_id"], reference=ref, path=str(path),
                         meta=f"{row['kind']}  /  {row['scope']}  /  {row['collection']}"))
    return rows


def _sounds(base: Path) -> list[dict]:
    rows = []
    local, prefix = project_folder.local_media(base, "sfx")
    roots = [(local, "project", prefix)]
    try:
        shared = asset_directory("sfx")
    except (ValueError, OSError):
        shared = None
    if shared:
        roots.append((shared, "personal", "shared:sfx"))
    seen = set()
    for root, scope, prefix in roots:
        if root.resolve() != root:
            continue
        for path, inside, name in _recordings(root):
            if path in seen:
                continue
            seen.add(path)
            title = name.rpartition(".")[0]
            if "__" in title:
                title = re.sub(r"__\d+$", "", title)
            rows.append(dict(key=path, title=title, meta=inside or root.name, path=path, kind="sound", scope=scope,
                             reference=f"{prefix}/{inside}/{name}" if inside else f"{prefix}/{name}"))
    return rows


def _audio_source(row: dict) -> str:
    return "audio_effects" if row["kind"] == "audio_effect" else "sounds"


def _in_group(category: str, row: dict, group: str) -> bool:
    if group == MINE:
        return bool(row.get("scope"))
    return (BROWSE["audio"][_audio_source(row)] if category == "audio" else row["group"]) == group


class Library:
    """Cache listings per category; a refresh rereads the disk."""

    def __init__(self, base: Path) -> None:
        self.base = Path(base)
        self._sound_cache: tuple[tuple[str, Path] | None, list[dict]] | None = None
        self._audio_matches: tuple[str, list[dict], bytes] | None = None
        self._watched: set[Path] = set()
        self._effect_version: tuple | None = None
        self._processor_version: tuple | None = None
        self._overlay_version: tuple | None = None
        self.reading = RLock()  # Tabs and previews share the same listings across threads.

    def stamp(self, category: str) -> tuple:
        """Return a value that changes when files of a tab or source are added or removed."""
        if category in ("audio", "audio_effects"):
            return _processor_stamp(self.base)
        if category == "visual":
            return self.stamp("effects"), self.stamp("overlays")
        if category != "overlays":
            return _effect_stamp(self.base)
        from clipflow.core.workspace import Workspace
        from clipflow.picture.overlays.files import roots

        paths = {folder for folder, _, _ in roots(Workspace(self.base))}
        stamps = []
        for path in sorted(paths | self._watched):
            try:
                stamps.append((str(path), path.stat().st_mtime_ns, path in paths))
            except OSError:
                pass
        return tuple(stamps)

    def listing(self, category: str, refresh: bool = False) -> list[dict]:
        """List everything in one source, reading the disk again only when it changed or on `refresh`."""
        if category not in CATEGORIES:
            raise ValueError("Unknown library section.")
        with self.reading:
            return self._listing(category, refresh)

    def _listing(self, category: str, refresh: bool) -> list[dict]:
        if category == "audio_effects":
            stamp = _processor_stamp(self.base)
            if refresh or stamp != self._processor_version:
                self._processors = _processors(stamp)
                self._audio_matches = None
                self._processor_version = stamp
            return self._processors
        if category == "effects":
            stamp = self.stamp(category)
            if refresh or stamp != self._effect_version:
                self._effect_rows = _effects(self.base)
                self._effect_version = stamp
            return self._effect_rows
        if category == "overlays":
            stamp = self.stamp(category)
            if refresh or stamp != self._overlay_version:
                visited: set = set()
                self._overlay_rows = _overlays(self.base, visited)
                self._watched = visited
                self._overlay_version = self.stamp(category)
            return self._overlay_rows
        chosen = project_folder.current()
        if refresh or self._sound_cache is None or self._sound_cache[0] != chosen:
            # A failed scan must not associate the previous project's sounds with the new folder.
            self._sound_cache = chosen, _sounds(self.base)
            self._audio_matches = None
        return self._sound_cache[1]

    def page(self, category: str, query: str = "", limit: int = LIMIT, *, offset: int = 0, group: str = "",
             closest: Sequence[str] = ()) -> dict:
        """Filter one whole tab, then return one page of it.

        Args:
            category: `visual` or `audio`.
            closest: Ids or references found by meaning; they come first, in this order.
        """
        folded = query.casefold()
        words = folded.split()
        unavailable = []
        stamp = None
        with self.reading:  # Another thread must not renew the stamp between the rows and their stamp.
            listing: list[dict] = []
            for source, family in BROWSE[category].items():
                try:
                    if category == "audio":
                        # Large sound catalogs only need browser rows for the visible page.
                        listing.extend(self.listing(source))
                    else:
                        listing.extend(_browser_row(source, family, row) for row in self.listing(source))
                except (OSError, ValueError, RuntimeError):
                    unavailable.append(source)
            if not unavailable:
                stamp = self._processor_version if category == "audio" else (self._effect_version, self._overlay_version)
        groups = [*BROWSE[category].values(), MINE]
        if group and group not in groups:
            group, offset = "", 0

        def matches(row):
            text = " ".join([row["title"], row["meta"], row.get("description", ""), row.get("slug", ""),
                             *row.get("tags", []), row.get("reference", ""), row.get("group", ""),
                             row.get("scope") or ""]).casefold()
            return all(w in text for w in words)

        order = {key: index for index, key in enumerate(closest)}

        def place(row):
            return order.get(row["key"], order.get(row.get("reference"), len(order)))

        rows = listing
        if words and category == "audio" and not group:
            # The second pass adds semantic hits. Keep one byte per row for the literal hits.
            previous = self._audio_matches
            if previous and folded.startswith(previous[0]) and listing == previous[1]:
                hits = previous[2]
                if folded != previous[0]:
                    hits = bytes(hit and matches(row) for row, hit in zip(listing, hits))
            else:
                hits = bytes(map(matches, listing))
            self._audio_matches = folded, listing, hits
            rows = [row for row, hit in zip(listing, hits) if hit or (order and place(row) < len(order))]
        else:
            if group:
                rows = [r for r in rows if _in_group(category, r, group)]
            if words:
                rows = [r for r in rows if (order and place(r) < len(order)) or matches(r)]
        if order:
            rows = sorted(rows, key=place)
        offset = max(0, min(offset, (len(rows) - 1) // limit * limit)) if limit > 0 else 0
        empty = ""
        if not rows:
            empty = f"Nothing matches '{query}'." if words else "Nothing here. Try All." if group else "Nothing here yet."
        items = rows[offset:offset + limit]
        if category == "audio":
            items = [_browser_row(source := _audio_source(row), BROWSE["audio"][source], row) for row in items]
        page = dict(items=items, total=len(rows), empty=empty, groups=groups, offset=offset, limit=limit,
                    unavailable=unavailable)
        return page if stamp is None else dict(page, stamp=stamp)

    def find(self, category: str, key: str) -> dict:
        """Only listed items can be previewed or played."""
        match = next((r for r in self.listing(category) if r["key"] == key), None)
        if match is None:
            raise ValueError("This item is no longer in the library.")
        return match


def _processor_stamp(base: Path) -> tuple:
    """Watch for modules added or removed in either library."""
    folders: list[tuple[str, int | None]] = []
    for root in (base / ".clipflow-library", library_root()):
        if root:
            path = root / "audio-effects"
            try:
                folders.append((str(path), direct(path).stat().st_mtime_ns))
            except (OSError, ValueError):
                folders.append((str(path), None))
    return tuple(folders)


def _processors(folders: tuple) -> list[dict]:
    """List the built-in processors and the Python files beside them without running any."""
    from clipflow.sound import processing

    roots = dict(zip(("project", "personal"), folders))
    rows = []
    for name in processing.EXAMPLES:
        title = {"highpass": "High Pass", "lowpass": "Low Pass"}.get(name, name.title())
        rows.append(dict(key="afx:" + name, kind="audio_effect", scope=None, path="", title=title,
                         meta="Built-in", reference=f"clipflow.afx.{name}",
                         description=getattr(processing, name).__doc__ + " Preview plays original, then processed."))
    for scope, (folder, modified) in roots.items():
        if modified is None:
            continue
        for path in sorted(Path(folder).glob("*.py")):
            try:
                if path.name.startswith(("_", ".")) or not direct(path).is_file() or path.stat().st_nlink != 1:
                    continue
            except (OSError, ValueError):
                continue
            rows.append(dict(key=f"audio:{scope}:{path.name}", kind="audio_effect", scope=scope,
                             path=str(path), title=path.stem.replace("_", " "),
                             meta=f"Python  /  {scope}", description=path.name))
    return rows


def audition(name: str, folder: Path) -> Path:
    """Render the same dry hit and its processed copy for comparison."""
    import numpy as np

    from clipflow.sound import effects, processing
    from clipflow.sound.audio import RATE, wav_bytes

    settings: dict[str, Any] = cast(dict, processing.EXAMPLES[name])
    target = folder / f"afx-{name}.wav"
    if not target.is_file():
        hit = effects.layer((effects.whoosh(seconds=0.3), 0, -10), (effects.impact(seconds=0.4, room=0), 0.25, 0))
        dry = np.pad(hit, ((0, RATE), (0, 0)))
        wet = getattr(processing, name)(dry, RATE, **settings)
        audio = np.concatenate((dry, wet))
        folder.mkdir(parents=True, exist_ok=True)
        target.write_bytes(wav_bytes(audio / max(1, np.abs(audio).max())))
    return target
