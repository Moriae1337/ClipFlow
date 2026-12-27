"""List local assets for the review player and find them by meaning."""

import json
import os
import re
import time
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
        from clipflow.sound.sfx.sound_cues import ready_sounds

        return ready_sounds(workspace, query)
    from clipflow.picture.trials.visual_audition import catalog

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


VIDEO = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aif", ".aiff"}
LIMIT = 300

CATEGORIES = ("effects", "transitions", "overlays", "sounds", "hyperframes", "blender")
# Browser tabs are projections over the original lists used for playback.
BROWSE = {
    "visual": {"effects": "Effects", "transitions": "Transitions", "overlays": "Overlays",
               "hyperframes": "Scenes", "blender": "Scenes"},
    "audio": {"sounds": "Sounds"},
}
PICTURED = ("overlays", "hyperframes", "blender")  # Sources whose rows show a small picture.
MINE = "Mine"  # A filter over every type: what was saved here or in the personal library.


def _browser_row(source: str, group: str, row: dict) -> dict:
    return dict(row, source=source, group=group, mine=bool(row.get("scope")) or group == "Scenes")


def _media_roots(base: Path) -> list[Path]:
    """The workspace output plus nested project outputs, where MCP runs are stored."""
    roots = [base / "output/mcp"]
    output = base / "output"
    if output.is_dir():
        roots += [p / "output/mcp" for p in output.iterdir() if p.is_dir() and (p / "output/mcp").is_dir()]
    return [r for r in roots if r.is_dir()]


def _recordings(root: Path) -> list[tuple[str, str, str]]:
    """Find sound files as `(path, folder inside root, name)`.

    Plain text instead of `Path`: a library holds thousands of files, and building the objects froze the window.
    """
    found: list[tuple[str, str, str]] = []
    for parent, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        inside = parent[len(str(root)):].strip(os.sep).replace(os.sep, "/")
        for name in files:
            if os.path.splitext(name)[1].lower() in AUDIO:
                found.append((os.path.join(parent, name), inside, name))
                if len(found) >= MAX_RECORDINGS:
                    return found
    return found


def _vfx_stamp(base: Path) -> tuple:
    """Watch only directories that receive atomic publications, including legacy recipes."""
    folders = [base / ".clipflow-recipes", base / ".clipflow-library/vfx/custom"]
    shared = library_root()
    if shared:
        root = shared / "effects/vfx"
        folders.extend([root, root / "recipes", root / "custom"])

    def modified(path):
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None

    return tuple((str(path), modified(path)) for path in folders)


def _visual_sections(base: Path) -> dict[str, list[dict]]:
    """Partition the same registry used by MCP without importing any saved Python."""
    from clipflow.core.workspace import Workspace
    from clipflow.picture.effects.search.catalog import unified_catalog
    from clipflow.picture.trials import visual_audition as vfx

    definitions = unified_catalog()["effects"]
    sections: dict[str, list] = {"effects": [], "transitions": []}
    for card in vfx.cards(Workspace(base)):
        custom = card.family == "custom"
        name = card.title if custom else card.key.split(":")[-1].replace("_", " ")
        group = (card.scope or "project") if custom else card.family
        if card.route == "python":
            group += "  /  Python"
        meta = group + (f"  up to {card.frames} frames" if card.frames else "")
        section = "transitions" if card.route == "transition" else "effects"
        if custom and "shot" in card.usage.placements:
            section = "effects"
        spec = definitions.get(card.key, {})
        controls = spec.get("stack", {}).get("fields", list(spec.get("animation", {}).get("params", {})))
        sections[section].append(dict(
            terms=card.terms, controls=controls, placements=card.usage.placements,
            key=card.key, title=name, meta=meta, kind="python" if card.route == "python" else "effect",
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
    chosen = project_folder.current()
    recipes = base / ".clipflow-library/sfx-recipes"
    roots = [(chosen[1] if chosen else None, recipes, "project", chosen[0] if chosen else "")]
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
        if root is None:
            continue
        for path, inside, name in _recordings(root):
            if path in seen:
                continue
            seen.add(path)
            row: dict[str, Any] = dict(key=path, title=re.sub(r"__\d+$", "", os.path.splitext(name)[0]), meta=inside or root.name,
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
    if category in ("effects", "transitions"):
        return "Custom" if row.get("scope") in ("project", "personal") else "Built-in"
    if category == "overlays":
        return row["kind"].capitalize()
    return row.get("group", "")


def _scene_json(path: Path) -> dict:
    """Read optional scene metadata without following links or loading large files."""
    try:
        if path.stat().st_size <= 65536 and path.resolve() == path.absolute():
            data = json.loads(path.read_bytes())
            if isinstance(data, dict):
                return data
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _scene_title(folder: Path, render: Path | None, prefix: str) -> str:
    """Label generic render files using the scene's own text and identifier."""
    def label(value: object) -> str:
        text = " ".join(value.split()) if isinstance(value, str) else ""
        return "" if text.casefold() in {"title", "clip", "output", "scene"} else text

    info = {}
    if render:
        name = label(render.stem) or label(_scene_json(render.with_suffix(render.suffix + ".json")).get("title"))
        if name:
            return name
        info = _scene_json(render.with_suffix(render.suffix + ".graphics.json"))
    params = info.get("parameters")
    if not isinstance(params, dict):
        params = _scene_json(folder / "params.json")
    slug = re.sub(r"[-_]+", " ", label(info.get("id"))).strip()
    style = slug.title() if slug.islower() else slug
    headline = label(params.get("headline"))
    if headline:
        parts = [label(params.get("subject")), headline]
    else:
        parts = [label(params.get("title")) or label(params.get("text")), style]
    title = " · ".join(dict.fromkeys(filter(None, parts)))
    if not title:
        return "Blender Scene" if prefix == "blender" else "HyperFrames Scene"
    return title if len(title) <= 72 else title[:71].rstrip() + "…"


def _scenes(base: Path, prefix: str) -> list[dict]:
    """One card per saved graphics run, showing its newest rendered version."""
    rows: list[dict] = []
    for root in _media_roots(base):
        for run in root.glob(prefix + "-*"):
            versions = sorted(v for v in run.glob("v[0-9]*") if v.is_dir())
            if not versions:
                continue
            latest = versions[-1]
            renders = sorted(p for p in latest.iterdir() if p.suffix.lower() in VIDEO)
            title = _scene_title(latest, renders[0] if renders else None, prefix)
            where = run.parent.parent.parent.name if root != base / "output/mcp" else "workspace"
            rows.append(dict(key=str(run), title=title, kind="scene", path=str(renders[0] if renders else latest),
                             meta=f"{len(versions)} version{'s' if len(versions) != 1 else ''}  {where}",
                             modified=latest.stat().st_mtime))
    counts: dict[str, int] = {}
    for row in sorted(rows, key=lambda r: (r["modified"], r["key"])):
        title = row["title"]
        counts[title] = counts.get(title, 0) + 1
        if counts[title] > 1:
            row["title"] = f"{title} ({counts[title]})"
    return sorted(rows, key=lambda r: r["modified"], reverse=True)


class Library:
    """Cache listings per category; a refresh rereads the disk."""

    def __init__(self, base: Path):
        self.base = Path(base)
        self.cache: dict[str, tuple[float, list[dict]]] = {}
        self.reading = RLock()  # Tabs, previews and warming up ask from their own threads; only one reads the disk.

    def warm(self) -> None:
        """Read what the other tabs show, so the first switch to them does not wait."""
        for source in (*BROWSE["visual"], *BROWSE["audio"]):
            try:
                self.listing(source)
            except (OSError, ValueError, RuntimeError):
                continue  # The tab itself reports what is unavailable.

    def visual_stamp(self, category="effects"):
        if category == "visual":
            return self.visual_stamp("effects"), self.visual_stamp("overlays")
        if category != "overlays":
            return _vfx_stamp(self.base)
        from clipflow.core.workspace import Workspace
        from clipflow.picture.overlays.assets import roots

        paths = {folder for folder, _, _ in roots(Workspace(self.base))}
        stamps = []
        for path in sorted(paths | getattr(self, "_watched", set())):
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
        if category in ("effects", "transitions"):
            stamp = self.visual_stamp()
            if refresh or stamp != getattr(self, "_visual_version", None):
                self._visual_rows = _visual_sections(self.base)
                self._visual_version = stamp
            return self._visual_rows[category]
        if category == "overlays":
            version = self.visual_stamp(category)
            if refresh or version != getattr(self, "_media_version", None):
                visited: set = set()
                self._media_rows = _overlays(self.base, visited)
                self._watched = visited
                self._media_version = self.visual_stamp(category)
            return self._media_rows
        stamp, rows = self.cache.get(category, (0.0, []))
        chosen = project_folder.current() if category == "sounds" else None
        if refresh or not stamp or category == "sounds" and chosen != getattr(self, "_sounds_from", None):
            self._sounds_from = chosen if category == "sounds" else getattr(self, "_sounds_from", None)
            rows = {
                "sounds": lambda: _sounds(self.base),
                "hyperframes": lambda: _scenes(self.base, "graphics"),
                "blender": lambda: _scenes(self.base, "blender"),
            }[category]()
            self.cache[category] = (time.time(), rows)
        return rows

    def page(self, category: str, query: str = "", limit: int = LIMIT, *, offset: int = 0, group: str = "",
             closest: Sequence[str] = ()) -> dict:
        """Filter the complete selected tab before slicing one page of results.

        Args:
            closest: Ids or references found by meaning; they come first, in this order.
        """
        words = query.casefold().split()
        section = "sounds" if category == "audio" else category
        unavailable = []
        stamp = None
        with self.reading:  # Another thread must not renew the stamp between the rows and their stamp.
            if category == "visual":
                listing: list[dict] = []
                for source, family in BROWSE[category].items():
                    try:
                        listing.extend(_browser_row(source, family, row) for row in self.listing(source))
                    except (OSError, ValueError, RuntimeError):
                        unavailable.append(source)
                groups = [*dict.fromkeys(BROWSE[category].values()), MINE]
                if not any(row["group"] == "Scenes" for row in listing):
                    groups.remove("Scenes")
                    if group == "Scenes":
                        group = ""
                        offset = 0
                if not unavailable:
                    stamp = self._visual_version, self._media_version
            else:
                listing = self.listing(section)
                groups = sorted({g for r in listing if (g := _group(section, r))})
                if category in ("effects", "transitions"):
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

        rows = [r for r in listing
                if (not group or (r["mine"] if group == MINE and category == "visual"
                                  else group == (r["group"] if category == "visual" else _group(section, r))))
                and (not words or place(r) < len(order) or matches(r))]
        rows.sort(key=place)
        offset = max(0, min(offset, (len(rows) - 1) // limit * limit)) if limit > 0 else 0
        empty = ""
        if not rows:
            empty = (f"Nothing matches '{query}'." if words else "Nothing here. Try All." if group
                     else "Nothing here yet." if category == "visual" else self.empty(section))
        items = rows[offset:offset + limit]
        if category == "audio":
            items = [_browser_row("sounds", row["group"], row) for row in items]
        page = dict(items=items, total=len(rows), empty=empty, groups=groups, offset=offset, limit=limit,
                    unavailable=unavailable)
        return page if stamp is None else dict(page, stamp=stamp)

    def empty(self, category: str) -> str:
        """Tell the user how this section gets filled."""
        shared = data_root()
        return {
            "effects": "No effects found. The ClipFlow installation may be incomplete.",
            "transitions": "No transitions found. The ClipFlow installation may be incomplete.",
            "overlays": "No overlays yet. Add images or videos to "
                        + (f"{shared / 'overlays'} or choose a project folder in Settings." if shared
                           else "a project folder: choose it in Settings."),
            "sounds": "No sounds yet. Add audio files to "
                      + (f"{shared / 'sfxs'} or choose a project folder in Settings." if shared
                         else "a project folder: choose it in Settings."),
            "hyperframes": "No typography scenes yet. Ask the agent for animated titles; each render is kept here.",
            "blender": "No Blender scenes yet. Ask the agent for a 3D title or depth effect; each render is kept here.",
        }[category]

    def find(self, category: str, key: str) -> dict:
        """Only listed items can be previewed or played."""
        match = next((r for r in self.listing(category) if r["key"] == key), None)
        if match is None:
            raise ValueError("This item is no longer in the library.")
        return match
