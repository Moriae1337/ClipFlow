"""List local assets for the review player and find them by meaning."""

import json
import os
import re
from concurrent.futures import Executor
from pathlib import Path
from threading import RLock
from typing import Any, Sequence

from clipflow.core import project_folder
from clipflow.core.paths import data_root, library_root

SHOWN = 24  # Weaker matches only add noise.
MAX_RECORDINGS = 20000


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
        from clipflow.sound.sfx.sound_search import ready_sounds

        return ready_sounds(workspace, query)
    from clipflow.picture.trials.visual_catalog import catalog

    return [item["id"] for item in catalog(workspace, query, images=False, limit=SHOWN)["items"]]


class Meaning:
    """Keep the models loaded between searches; closing frees their memory."""

    def __init__(self, base: Path):
        self.base = base
        self.pool: Executor | None = None

    def search(self, category: str, query: str) -> list[str]:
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
        pool, self.pool = self.pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aif", ".aiff"}
LIMIT = 300

# Browser tabs are projections over the original lists used for playback.
BROWSE = {
    # Renders of an edit stay in its own folders. A graphic the user saved is an overlay.
    "visual": {"effects": "Effects", "transitions": "Transitions", "overlays": "Overlays"},
    "audio": {"sounds": "Sounds", "audio_effects": "Audio Effects"},
}
CATEGORIES = tuple(source for tab in BROWSE.values() for source in tab)
AUDIO_EFFECT_GROUP = BROWSE["audio"]["audio_effects"]
PICTURED = ("overlays",)  # Sources whose rows show a small picture.
MINE = "Mine"  # A filter over every type: what was saved here or in the personal library.


def _browser_row(source: str, group: str, row: dict) -> dict:
    return dict(row, source=source, group=group, mine=bool(row.get("scope")))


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


def _vfx_stamp(base: Path) -> tuple:
    """Watch the directories that receive published recipes and Python effects."""
    folders = [base / ".clipflow-recipes", base / ".clipflow-library/vfx/custom"]
    shared = library_root()
    if shared:
        root = shared / "effects/vfx"
        folders.extend([root / "recipes", root / "custom"])

    def modified(path):
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    return tuple((str(path), modified(path)) for path in folders)


def visual_sources():
    """Load effect definitions independently of reading the current project's catalog."""
    from clipflow.picture.effects import basic
    from clipflow.picture.trials import visual_catalog

    return basic, visual_catalog


def _visual_sections(base: Path) -> dict[str, list[dict]]:
    """List the basic effects and what the user saved, without importing any saved Python."""
    from clipflow.core.workspace import Workspace
    basic, vfx = visual_sources()
    sections: dict[str, list] = {"effects": [], "transitions": []}
    for name in basic.EXAMPLES:
        about = (getattr(basic, name).__doc__ or "").partition("\n")[0]
        sections["effects"].append(dict(
            key="fx:" + name, reference=f"clipflow.sdk.fx.{name}", title=name.replace("_", " "), meta="basic",
            kind="effect", path="", description=about, tags=[], slug=name, scope=None))
    saved, _ = vfx.saved_cards(Workspace(base))
    for card in saved:
        group = card.scope or "project"
        if card.route == "python":
            group += "  /  Python"
        meta = group + (f"  up to {card.frames} frames" if card.frames else "")
        section = "transitions" if card.route == "transition" else "effects"
        if "shot" in card.usage.placements:
            section = "effects"
        sections[section].append(dict(
            terms=card.terms, placements=card.usage.placements,
            key=card.key, title=card.title, meta=meta, kind="python" if card.route == "python" else "effect",
            path="", description=card.description, tags=list(card.tags), slug=card.slug, scope=card.scope,
        ))
    return sections


def _overlays(base: Path, visited: set[Path]) -> list[dict]:
    from clipflow.core.workspace import Workspace
    from clipflow.picture.overlays.assets import entries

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
    from clipflow.core.contracts.sound.sfx import SoundManifest
    from clipflow.core.paths import asset_directory

    rows = []
    local, prefix = project_folder.local_media(base, "sfx")
    recipes = base / ".clipflow-library/sfx-recipes"
    roots = [(local, recipes, "project", prefix)]
    try:
        shared = asset_directory("sfx")
    except (ValueError, OSError):
        shared = None
    if shared:
        roots.append((shared, shared / "recipes", "personal", "shared:sfx"))
    seen = set()
    for root, recipes, scope, prefix in roots:
        for recipe in sorted(recipes.glob("*.json")):
            if str(recipe) in seen or recipe.resolve() != recipe.absolute():
                continue
            seen.add(str(recipe))
            try:
                data = json.loads(recipe.read_text(encoding="utf8"))
                layers = len(data.get("tracks") or data.get("sources", {}))
                rows.append(dict(key=str(recipe), title=str(data.get("name") or recipe.stem), kind="recipe",
                                 meta=f"recipe  {layers} layers", path=str(recipe), scope=scope, group="Recipes"))
            except (OSError, ValueError, AttributeError, TypeError):
                continue
        if root.resolve() != root:
            continue
        for path, inside, name in _recordings(root):
            if path in seen:
                continue
            seen.add(path)
            title = name.rpartition(".")[0]
            if "__" in title:
                title = re.sub(r"__\d+$", "", title)
            row: dict[str, Any] = dict(key=path, title=title, meta=inside or root.name,
                       path=path, kind="sound", scope=scope, group="Recordings",
                       reference=f"{prefix}/{inside}/{name}" if inside else f"{prefix}/{name}")
            if inside.startswith("custom/") and inside.count("/") == 1:
                manifest = Path(path).with_name("manifest.json")
                try:
                    if manifest.resolve() == manifest.absolute() and manifest.stat().st_size <= 65536:
                        info = SoundManifest.model_validate_json(manifest.read_bytes())
                        if manifest.parent.name == info.wav_sha256[:24]:
                            row.update(title=info.title, description=info.description, tags=info.tags,
                                       parameters=info.parameters, meta=f"Python  /  {scope}", group="Generators")
                except (ValueError, OSError):
                    pass
            rows.append(row)
    return rows


def _group(category: str, row: dict) -> str:
    """Return a browsing filter independent of the underlying render route."""
    if row["kind"] == "audio_effect":
        return AUDIO_EFFECT_GROUP
    if category in ("effects", "transitions"):
        return "Custom" if row.get("scope") in ("project", "personal") else "Built-in"
    if category == "overlays":
        return row["kind"].capitalize()
    return row.get("group", "")


def _audio_source(row: dict) -> str:
    return "audio_effects" if row["kind"] == "audio_effect" else "sounds"


def _in_group(category: str, row: dict, group: str) -> bool:
    if group == MINE and category in ("visual", "audio", "audio_effects"):
        return bool(row.get("scope"))
    if category == "audio" and group in BROWSE["audio"].values():
        return BROWSE["audio"][_audio_source(row)] == group
    return group == _group(category, row)


class Library:
    """Cache listings per category; a refresh rereads the disk."""

    def __init__(self, base: Path):
        self.base = Path(base)
        self._sound_cache: tuple[tuple[str, Path] | None, list[dict]] | None = None
        self._audio_matches: tuple[str, list[dict], bytes] | None = None
        self._watched: set[Path] = set()
        self._visual_version: tuple | None = None
        self._processor_version: tuple | None = None
        self._media_version: tuple | None = None
        self.reading = RLock()  # Tabs and previews share the same listings across threads.

    def visual_stamp(self, category="effects"):
        if category in ("audio", "audio_effects"):
            from clipflow.live.library import audio_effects

            return audio_effects.stamp(self.base)
        if category == "visual":
            return self.visual_stamp("effects"), self.visual_stamp("overlays")
        if category != "overlays":
            return _vfx_stamp(self.base)
        from clipflow.core.workspace import Workspace
        from clipflow.picture.overlays.assets import roots

        paths = {folder for folder, _, _ in roots(Workspace(self.base))}
        stamps = []
        for path in sorted(paths | self._watched):
            try:
                stamps.append((str(path), path.stat().st_mtime_ns, path in paths))
            except OSError:
                pass
        return tuple(stamps)

    def listing(self, category: str, refresh: bool = False) -> list[dict]:
        if category not in CATEGORIES:
            raise ValueError("Unknown library section.")
        with self.reading:
            return self._listing(category, refresh)

    def _listing(self, category: str, refresh: bool) -> list[dict]:
        if category == "audio_effects":
            from clipflow.live.library import audio_effects

            stamp = audio_effects.stamp(self.base)
            if refresh or stamp != self._processor_version:
                self._processors = audio_effects.listing(stamp)
                self._audio_matches = None
                self._processor_version = stamp
            return self._processors
        if category in ("effects", "transitions"):
            stamp = self.visual_stamp()
            if refresh or stamp != self._visual_version:
                self._visual_rows = _visual_sections(self.base)
                self._visual_version = stamp
            return self._visual_rows[category]
        if category == "overlays":
            version = self.visual_stamp(category)
            if refresh or version != self._media_version:
                visited: set = set()
                self._media_rows = _overlays(self.base, visited)
                self._watched = visited
                self._media_version = self.visual_stamp(category)
            return self._media_rows
        chosen = project_folder.current()
        if refresh or self._sound_cache is None or self._sound_cache[0] != chosen:
            # A failed scan must not associate the previous project's sounds with the new folder.
            self._sound_cache = chosen, _sounds(self.base)
            self._audio_matches = None
        return self._sound_cache[1]

    def page(self, category: str, query: str = "", limit: int = LIMIT, *, offset: int = 0, group: str = "",
             closest: Sequence[str] = ()) -> dict:
        """Filter the complete selected tab before slicing one page of results.

        Args:
            closest: Ids or references found by meaning; they come first, in this order.
        """
        folded = query.casefold()
        words = folded.split()
        unavailable = []
        stamp = None
        with self.reading:  # Another thread must not renew the stamp between the rows and their stamp.
            if category in BROWSE:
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
                groups = list(BROWSE[category].values())
                if category == "audio":
                    types = sorted({row["group"] for row in listing if row.get("group")})
                    if len(types) > 1 or group in types:
                        groups.extend(types)
                elif not any(row["group"] == "Transitions" for row in listing):  # It holds only saved ones.
                    groups.remove("Transitions")
                groups.append(MINE)
                if group and group not in groups:
                    group, offset = "", 0
                if not unavailable:
                    stamp = self._processor_version if category == "audio" else (self._visual_version, self._media_version)
            else:
                listing = self.listing(category)
                groups = sorted({g for r in listing if (g := _group(category, r))})
                if category == "audio_effects":
                    groups = []
                    stamp = self._processor_version
                elif category in ("effects", "transitions"):
                    stamp = self._visual_version
                elif category == "overlays":
                    stamp = self._media_version

        def matches(row):
            if category == "overlays":
                from clipflow.picture.overlays.assets import matches_labels

                return matches_labels(row, words)
            text = " ".join([row["title"], row["meta"], row.get("description", ""), row.get("slug", ""),
                             row.get("terms", ""), *row.get("tags", []), row.get("reference", ""), row.get("group", ""),
                             row.get("scope") or "", *row.get("placements", ())]).casefold()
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
            empty = (f"Nothing matches '{query}'." if words else "Nothing here. Try All." if group
                     else "Nothing here yet." if category in BROWSE else self.empty(category))
        items = rows[offset:offset + limit]
        if category in ("audio", "audio_effects"):
            items = [_browser_row(_audio_source(row), _group(category, row), row) for row in items]
        page = dict(items=items, total=len(rows), empty=empty, groups=groups, offset=offset, limit=limit,
                    unavailable=unavailable)
        return page if stamp is None else dict(page, stamp=stamp)

    def empty(self, category: str) -> str:
        """Tell the user how this section gets filled."""
        shared = data_root()
        return {
            "effects": "No effects found. The ClipFlow installation may be incomplete.",
            "audio_effects": "No audio effects found.",
            "transitions": "No saved transitions yet. Ask the agent to save one you like.",
            "overlays": "No overlays yet. Add images or videos to "
                        + (f"{shared / 'overlays'} or choose a project folder in Settings." if shared
                           else "a project folder: choose it in Settings."),
            "sounds": "No sounds yet. Add audio files to "
                      + (f"{shared / 'sfxs'} or choose a project folder in Settings." if shared
                         else "a project folder: choose it in Settings."),
        }[category]

    def find(self, category: str, key: str) -> dict:
        """Only listed items can be previewed or played."""
        match = next((r for r in self.listing(category) if r["key"] == key), None)
        if match is None:
            raise ValueError("This item is no longer in the library.")
        return match
