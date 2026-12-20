"""Browse local assets for the review player: sources, effects, overlays, sounds and saved scenes."""

import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Optional

from clipflow.infrastructure.data_paths import configured_catalog, data_root, library_root

VIDEO = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aif", ".aiff"}
LIMIT = 300

# id, label, what it is and why it matters
CATEGORIES = (
    ("sources", "Sources", "Episodes and clips ClipFlow has analyzed. Shots, speech and descriptions are cached, "
     "so the agent can search them by meaning instead of rewatching."),
    ("effects", "Effects", "Looks the agent can audition on a shot: color, blur, glow, distortion, blends and motion. "
     "Python effects show their saved demo. Other previews compare the original and treated picture."),
    ("transitions", "Transitions", "Cuts with movement between two shots: shakes, wipes, slides, light and digital "
     "glitches. Your own saved transitions appear here too."),
    ("overlays", "Assets + overlays", "Project and shared assets/ and overlays/ folders. Filter by file name or path."),
    ("sounds", "Sounds", "Local sound effects and your layered sound recipes. Search by file name; "
     "the agent can also search them by meaning when sound search is set up."),
    ("music", "Music", "Songs next to your projects and in music folders: the tracks edits are cut to. "
     "Listen before asking the agent to cut to one."),
    ("hyperframes", "HyperFrames", "Animated typography scenes the agent built. Each keeps its HTML scene, "
     "so it can be reopened and re-rendered with new text or timing."),
    ("blender", "Blender", "3D scenes the agent built: titles with depth, camera moves, occlusion. "
     "Each keeps its scene script and .blend file for another revision."),
)
ABOUT = {c[0]: c[2] for c in CATEGORIES}

# Browser tabs are projections over the original lists used for playback.
BROWSE = {
    "media": {"sources": "Sources", "music": "Music"},
    "visual": {"effects": "Effects", "transitions": "Effects", "overlays": "Assets",
               "hyperframes": "Scenes", "blender": "Scenes"},
    "audio": {"sounds": "Sounds"},
}


def browser_counts(counts: list[dict]) -> list[dict]:
    """Combine source totals without counting a placement as another item."""
    totals = {item["id"]: item["count"] for item in counts}
    result = []
    for tab, sources in BROWSE.items():
        values = [totals[key] for key in sources]
        result.append(dict(id=tab, label=tab.title(), count=sum(values) if None not in values else None))
    return result


def _browser_row(source, group, row):
    origin = row.get("scope") or ("built-in" if group == "Effects" else "project")
    uses = row.get("placements", ("overlay",) if source == "overlays" else ())
    subtype = ""
    if group == "Scenes":
        subtype = "Blender" if source == "blender" else "HyperFrames"
    elif group == "Assets":
        subtype = row["kind"].capitalize()
    return dict(row, source=source, group=group, origin="personal" if origin == "shared" else origin,
                placements=uses, subtype=subtype)



def _media_roots(base: Path) -> list[Path]:
    """The workspace output plus nested project outputs, where MCP runs are stored."""
    roots = [base / "output/mcp"]
    output = base / "output"
    if output.is_dir():
        roots += [p / "output/mcp" for p in output.iterdir() if p.is_dir() and (p / "output/mcp").is_dir()]
    return [r for r in roots if r.is_dir()]


def _walk(folder: Path, suffixes: set, cap: int = 20000) -> list[Path]:
    found = []
    if not folder.is_dir():
        return found
    for parent, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if Path(name).suffix.lower() in suffixes:
                found.append(Path(parent) / name)
                if len(found) >= cap:
                    return found
    return found


def _sources(base: Path) -> list[dict]:
    """Read catalogs read-only; never create or migrate one from the viewer."""
    catalogs = [base / ".clipflow-library/catalog.sqlite3"]
    try:
        configured = configured_catalog(base.resolve())
        if configured:
            catalogs.insert(0, configured)
    except (OSError, ValueError):
        pass
    rows, seen = [], set()
    for catalog in catalogs:
        if not catalog.is_file():
            continue
        try:
            with closing(sqlite3.connect(f"file:{catalog.as_posix()}?mode=ro", uri=True, timeout=1)) as db:
                shots = dict(db.execute(
                    "SELECT a.source_id, count(s.shot_id) FROM analyses a JOIN shots s USING (analysis_id) "
                    "GROUP BY a.source_id"))
                speech = {r[0] for r in db.execute("SELECT DISTINCT source_id FROM transcripts")}
                for source_id, path in db.execute("SELECT source_id, path FROM sources"):
                    if path in seen:
                        continue
                    seen.add(path)
                    meta = [f"{shots.get(source_id, 0)} shots"]
                    if source_id in speech:
                        meta.append("speech")
                    rows.append(dict(key=path, title=Path(path).name, meta="  ".join(meta), path=path,
                                     kind="video", missing=not Path(path).is_file()))
        except sqlite3.Error:
            continue
    return rows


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
    from clipflow.application.mcp import vfx
    from clipflow.application.mcp.workspace import Workspace

    from clipflow.application.editing.effect_catalog import unified_catalog

    definitions = unified_catalog()["effects"]
    sections = {"effects": [], "transitions": []}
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
    from clipflow.application.mcp.visual_assets import entries
    from clipflow.application.mcp.workspace import Workspace

    ws = Workspace(base)
    rows = []
    for row in entries(ws, visited=visited):
        ref = row["path"]
        try:
            path = ws.root / ref if row["scope"] == "project" else ws.visual_asset(ref)
        except (OSError, ValueError):
            continue
        rows.append(dict(row, key=row["asset_id"], reference=ref, path=str(path),
                         meta=f"{row['kind']}  /  {row['scope']}  /  {row['collection']}"))
    return rows


def _sounds(base: Path) -> list[dict]:
    from clipflow.contracts.custom_sfx import SoundManifest
    from clipflow.infrastructure.asset_paths import asset_directory

    rows = []
    roots = [(base / "sfxs", base / ".clipflow-library/sfx-recipes", "project")]
    try:
        shared = asset_directory("sfx")
    except (ValueError, OSError):
        shared = None
    if shared:
        roots.append((shared, shared / "recipes", "personal"))
    seen = set()
    for root, recipes, scope in roots:
        for recipe in sorted(recipes.glob("*.json")):
            if recipe in seen or recipe.resolve() != recipe.absolute():
                continue
            seen.add(recipe)
            try:
                data = json.loads(recipe.read_text(encoding="utf8"))
                layers = len(data.get("tracks") or data.get("sources", {}))
                rows.append(dict(key=str(recipe), title=str(data.get("name") or recipe.stem), kind="recipe",
                                 meta=f"recipe  {layers} layers", path=str(recipe), scope=scope, group="Recipes"))
            except (OSError, ValueError, AttributeError, TypeError):
                continue
        for path in _walk(root, AUDIO):
            if path in seen:
                continue
            seen.add(path)
            relative = path.relative_to(root)
            row = dict(key=str(path), title=path.stem, meta=relative.parent.as_posix() if path.parent != root
                       else root.name, path=str(path), kind="sound", scope=scope, group="Recordings",
                       reference=("shared:sfx/" if scope == "personal" else "sfxs/") + relative.as_posix())
            if len(relative.parts) == 3 and relative.parts[0] == "custom":
                manifest = path.with_name("manifest.json")
                try:
                    if manifest.resolve() == manifest.absolute() and manifest.stat().st_size <= 65536:
                        info = SoundManifest.model_validate_json(manifest.read_bytes())
                        if path.parent.name == info.wav_sha256[:24]:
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


def _scenes(base: Path, prefix: str) -> list[dict]:
    """One card per saved graphics run, showing its newest rendered version."""
    rows = []
    for root in _media_roots(base):
        for run in root.glob(prefix + "-*"):
            versions = sorted(v for v in run.glob("v[0-9]*") if v.is_dir())
            if not versions:
                continue
            latest = versions[-1]
            renders = sorted(p for p in latest.iterdir() if p.suffix.lower() in VIDEO)
            title = renders[0].stem if renders else run.name
            where = run.parent.parent.parent.name if root != base / "output/mcp" else "workspace"
            rows.append(dict(key=str(run), title=title, kind="scene", path=str(renders[0] if renders else latest),
                             meta=f"{len(versions)} version{'s' if len(versions) != 1 else ''}  {where}",
                             modified=latest.stat().st_mtime))
    return sorted(rows, key=lambda r: r["modified"], reverse=True)


class Library:
    """Cache listings per category; a refresh rereads the disk."""

    def __init__(self, base: Path):
        self.base = Path(base)
        self.cache: dict[str, tuple[float, list[dict]]] = {}

    def visual_stamp(self, category="effects"):
        if category == "visual":
            return self.visual_stamp("effects"), self.visual_stamp("overlays")
        if category != "overlays":
            return _vfx_stamp(self.base)
        from clipflow.application.mcp.visual_assets import roots
        from clipflow.application.mcp.workspace import Workspace

        paths = {folder for folder, _, _ in roots(Workspace(self.base))}
        stamps = []
        for path in sorted(paths | getattr(self, "_watched", set())):
            try:
                stamps.append((str(path), path.stat().st_mtime_ns, path in paths))
            except OSError:
                pass
        return tuple(stamps)

    def listing(self, category: str, refresh: bool = False) -> list[dict]:
        if category not in ABOUT:
            raise ValueError("Unknown library section.")
        if category in ("effects", "transitions"):
            stamp = self.visual_stamp()
            if refresh or stamp != getattr(self, "_visual_version", None):
                self._visual_rows = _visual_sections(self.base)
                self._visual_version = stamp
            return self._visual_rows[category]
        if category == "overlays":
            version = self.visual_stamp(category)
            if refresh or version != getattr(self, "_media_version", None):
                visited = set()
                self._media_rows = _overlays(self.base, visited)
                self._watched = visited
                self._media_version = self.visual_stamp(category)
            return self._media_rows
        stamp, rows = self.cache.get(category, (0.0, []))
        if refresh or not stamp:
            rows = {
                "sources": lambda: _sources(self.base),
                "sounds": lambda: _sounds(self.base),
                "music": lambda: _music(self.base),
                "hyperframes": lambda: _scenes(self.base, "graphics"),
                "blender": lambda: _scenes(self.base, "blender"),
            }[category]()
            self.cache[category] = (time.time(), rows)
        return rows

    def counts(self, refresh: bool = False) -> list[dict]:
        result = []
        for key, label, about in CATEGORIES:
            try:
                count = len(self.listing(key, refresh and key != "transitions"))
            except Exception:  # One broken source must not hide the others.
                count = None
            result.append(dict(id=key, label=label, about=about, count=count))
        return result

    def page(self, category: str, query: str = "", limit: int = LIMIT, *,
             offset: int = 0, group: str = "", origin: str = "", placement: str = "", subtype: str = "") -> dict:
        """Filter the complete selected tab before slicing one page of results."""
        words = query.casefold().split()
        section = "sounds" if category == "audio" else category
        combined = category in ("visual", "media")
        unavailable = []
        if combined:
            listing = []
            for source, family in BROWSE[category].items():
                try:
                    entries = self.listing(source)
                except (OSError, ValueError, RuntimeError):
                    unavailable.append(source)
                    continue
                listing.extend(_browser_row(source, family, row) for row in entries)
            groups = list(dict.fromkeys(BROWSE[category].values()))
        else:
            listing = self.listing(section)
            groups = sorted({g for r in listing if (g := _group(section, r))})

        def matches(row):
            if category == "overlays":
                from clipflow.application.mcp.visual_assets import matches_labels

                return matches_labels(row, words)
            text = " ".join([row["title"], row["meta"], row.get("description", ""),
                             row.get("slug", ""), row.get("terms", ""), *row.get("tags", []),
                             row.get("reference", ""), row.get("subtype", ""), row.get("group", ""), row.get("scope") or "",
                             row.get("origin", ""), *row.get("placements", ())]).casefold()
            return all(w in text for w in words)

        rows = [r for r in listing
                if (not group or group == (r["group"] if combined else _group(section, r)))
                and (not origin or origin == r.get("origin", r.get("scope")))
                and (not placement or placement in r.get("placements", ()))
                and (not subtype or subtype == r.get("subtype"))
                and (not words or matches(r))]
        offset = max(0, min(offset, (len(rows) - 1) // limit * limit)) if limit > 0 else 0
        empty = ""
        if not rows:
            if words:
                empty = f"Nothing matches '{query}'."
            elif group or origin or placement or subtype:
                empty = "No matches. Try clearing a filter."
            elif combined:
                empty = f"No {category} items yet."
            else:
                empty = self.empty(section)
        items = rows[offset:offset + limit]
        if category == "audio":
            items = [_browser_row("sounds", row["group"], row) for row in items]
        page = dict(items=items, total=len(rows), about=ABOUT.get(category, ""), empty=empty,
                    groups=groups, offset=offset, limit=limit, unavailable=unavailable)
        if combined:
            page["visual_counts"] = {category: len(listing) if not unavailable else None}
            if category == "visual" and not unavailable:
                page["stamp"] = self._visual_version, self._media_version
        if category in ("effects", "transitions"):
            page["stamp"] = self._visual_version
            page["visual_counts"] = {k: len(v) for k, v in self._visual_rows.items()}
        if category == "overlays":
            page["stamp"] = self._media_version
            page["visual_counts"] = {"overlays": len(self._media_rows)}
        return page

    def empty(self, category: str) -> str:
        """Tell the user how this section gets filled."""
        shared = data_root()
        return {
            "sources": "No analyzed sources yet. The agent analyzes an episode the first time it searches it.",
            "effects": "No effects found. The ClipFlow installation may be incomplete.",
            "transitions": "No transitions found. The ClipFlow installation may be incomplete.",
            "overlays": "No overlays yet. Add images, videos or .ass scripts to assets/ or overlays/.",
            "sounds": f"No sounds yet. Put audio files into {self.base / 'sfxs'}"
                      + (f" or {shared / 'sfxs'}." if shared else "."),
            "music": f"No songs found. Put audio files into {self.base / 'music'} or next to a project, "
                     "for example a folder per edit with its song.",
            "hyperframes": "No typography scenes yet. Ask the agent for animated titles; each render is kept here.",
            "blender": "No Blender scenes yet. Ask the agent for a 3D title or depth effect; each render is kept here.",
        }[category]

    def find(self, category: str, key: str) -> dict:
        """Only listed items can be previewed or played."""
        match = next((r for r in self.listing(category) if r["key"] == key), None)
        if match is None:
            raise ValueError("This item is no longer in the library.")
        return match


def _name(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]


def _write_png(pixels, target: Path) -> Path:
    import cv2

    ok, data = cv2.imencode(".png", pixels)
    if not ok:
        raise ValueError("Preview could not be encoded.")
    staging = target.with_suffix(".part")
    staging.write_bytes(data.tobytes())
    staging.replace(target)
    return target


def thumbnail(video: Path, folder: Path, width: int = 224) -> Path:
    """Write a PNG of the frame about a third into the video, reusing it while the file is unchanged."""
    import av
    import cv2

    info = video.stat()
    target = folder / f"{_name(video.resolve(), info.st_size, info.st_mtime_ns, width)}.png"
    if target.is_file():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    with av.open(str(video)) as movie:
        stream = movie.streams.video[0]
        if movie.duration:
            movie.seek(int(movie.duration / 3), backward=True)
        frame = next(movie.decode(stream))
        pixels = frame.to_ndarray(format="bgra" if "a" in frame.format.name else "bgr24")
    if pixels.shape[2] == 4:  # Graphics often carry alpha; show them over a dark checker.
        import numpy as np

        alpha = pixels[:, :, 3:] / 255.0
        checker = np.indices(pixels.shape[:2]).sum(0) // 16 % 2
        ground = np.where(checker[..., None], 34, 22).astype(np.float64)
        pixels = (pixels[:, :, :3] * alpha + ground * (1 - alpha)).astype(np.uint8)
    height = max(1, round(pixels.shape[0] * width / pixels.shape[1]))
    return _write_png(cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA), target)


def waveform(sound: Path, folder: Path, width: int = 448, height: int = 120) -> Path:
    """Draw a peak waveform of the whole sound (up to 20 minutes), so x maps to the playback position."""
    import av
    import cv2
    import numpy as np

    info = sound.stat()
    target = folder / f"{_name(sound.resolve(), info.st_size, info.st_mtime_ns, 'wave-full')}.png"
    if target.is_file():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    chunks, total = [], 0
    with av.open(str(sound)) as media:
        stream = media.streams.audio[0]
        rate = stream.rate or 44100
        for frame in media.decode(stream):
            data = frame.to_ndarray().astype(np.float32)
            if frame.format.is_packed:
                data = data.reshape(-1, len(frame.layout.channels)).T
            peaks = np.abs(data).max(axis=0)
            blocks = -(-len(peaks) // 256)  # Keep one peak per 256 samples: songs stay small in memory.
            chunks.append(np.pad(peaks, (0, blocks * 256 - len(peaks))).reshape(blocks, 256).max(axis=1))
            total += data.shape[-1]
            if total > rate * 1200:
                break
    samples = np.concatenate(chunks) if chunks else np.zeros(1)
    if samples.size < width:  # A short hit still fills the picture instead of leaving gaps.
        samples = np.interp(np.linspace(0, samples.size - 1, width), np.arange(samples.size), samples)
    peak = float(samples.max()) or 1.0
    columns = np.array_split(samples / peak, width)
    image = np.full((height, width, 3), (26, 23, 21), np.uint8)
    middle = height // 2
    for x, column in enumerate(columns):
        level = int((column.max() if column.size else 0) * (middle - 6))
        cv2.line(image, (x, middle - level), (x, middle + level), (159, 224, 104), 1)
    return _write_png(image, target)


def preview(library: Library, category: str, key: str, folder: Path) -> dict:
    """Render the detail picture for one listed item and say how it plays.

    ``play`` is ``audio`` or ``video`` with the file in ``media``; ``motion`` asks for the item on the preview clip.
    """
    import cv2

    item = library.find(category, key)
    result = dict(item, play=None, media=None, motion=False)
    image: Optional[Path] = None
    path = Path(item["path"]) if item.get("path") else None
    present = path is not None and path.is_file()
    if item["kind"] == "python":
        from clipflow.application.editing.custom_vfx_library import CustomVFXLibrary

        try:
            package = CustomVFXLibrary(library.base).inspect(item["slug"], personal=item["scope"] == "personal")
            if key != "python:" + package["revision"]:
                raise ValueError("The selected effect changed. Refresh the library.")
            movie = Path(package["path"]) / "preview.mp4"
            image = thumbnail(movie, folder, width=448)
            result.update(play="video", media=str(movie), path=str(movie))
        except (OSError, ValueError) as error:
            result["problem"] = str(error)[:240]
    elif category in ("effects", "transitions"):
        from clipflow.application.mcp import vfx
        from clipflow.application.mcp.workspace import Workspace

        target = folder / f"{_name('vfx', key)}.png"
        if not target.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            _write_png(cv2.cvtColor(vfx.preview(Workspace(library.base), key), cv2.COLOR_RGB2BGR), target)
        image, result["motion"] = target, True
    elif item["kind"] == "recipe":
        data = json.loads(path.read_text(encoding="utf8"))
        result["layers"] = [Path(k.split(":", 1)[-1]).name for k in data.get("sources", {})][:12]
        try:
            media = recipe_audio(library.base, path, folder)
            image, result["play"], result["media"] = waveform(media, folder), "audio", str(media)
        except (OSError, ValueError, KeyError) as error:
            result["problem"] = str(error)[:240]
    elif not present:
        result["missing"] = path is not None
    elif item["kind"] in ("sound", "music"):
        image, result["play"], result["media"] = waveform(path, folder), "audio", str(path)
    elif category == "overlays":
        result["motion"] = True
        if item["kind"] == "image":
            image = path
        elif item["kind"] == "video":
            image = thumbnail(path, folder, width=448)
    elif path.suffix.lower() in VIDEO:
        image, result["play"], result["media"] = thumbnail(path, folder, width=448), "video", str(path)
    result["image"] = str(image) if image else None
    result["playable"] = result["play"] == "audio"  # The Windows player plays sounds only.
    return result


SAMPLE_FRAMES = 72  # Three seconds at 24 fps: long enough to see motion, quick to render.
SAMPLE_WIDTH = 480


def sample_source(video: Optional[Path] = None) -> tuple[list, int, float]:
    """Return RGBA float frames, the transition cut frame and the fps of the preview clip.

    Without ``video`` the built-in plate is drawn: ``01`` then ``02``, so transitions have two shots.
    :raises ValueError: when the chosen video cannot be read.
    """
    from clipflow.application.editing.vfx_preview import sample

    if video is None:
        half = SAMPLE_FRAMES // 2
        return [sample(int(i >= half), i) for i in range(SAMPLE_FRAMES)], half, 24.0
    import av
    import cv2
    import numpy as np

    frames, fps = [], 24.0
    try:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or 24)
            for frame in container.decode(stream):
                image = frame.to_ndarray(format="rgb24")
                height = round(image.shape[0] * SAMPLE_WIDTH / image.shape[1] / 2) * 2
                image = cv2.resize(image, (SAMPLE_WIDTH, max(2, height)), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(image, cv2.COLOR_RGB2RGBA).astype(np.float32) / 255)
                if len(frames) >= SAMPLE_FRAMES:
                    break
    except (av.FFmpegError, OSError, IndexError) as error:
        raise ValueError(f"Cannot read the preview video: {error}") from error
    if len(frames) < 2:
        raise ValueError("The preview video needs at least two frames.")
    return frames, len(frames) // 2, fps


def motion(base: Path, key: str, source: list, cut: int, *, shot: bool = False) -> tuple[list, list]:
    """Render ``key`` over the preview clip; returns plain and treated RGB uint8 frames of equal length."""
    from clipflow.application.editing.vfx_preview import rgb
    from clipflow.application.mcp import vfx
    from clipflow.application.mcp.workspace import Workspace

    plain = [rgb(frame) for frame in source]
    treated = list(plain)
    for index, image in vfx.motion(Workspace(base), key, source, cut, shot=shot):
        if 0 <= index < len(treated):
            treated[index] = image
    return plain, treated


# Playback for every listed kind ---------------------------------------------------------

# Code, generated output and sound-effect folders never hold the songs an edit is cut to.
_NOT_MUSIC = {"output", "sfxs", "overlays", "clipflow", "tests", "docs", "scripts", "templates", "node_modules"}


def _music(base: Path) -> list[dict]:
    """Songs next to the workspace's projects (``chrollo/victim.mp3``) and in music folders."""
    found: dict[str, Path] = {}
    roots = [base / "music"]
    shared = data_root()
    if shared:
        roots.append(shared / "music")
    for root in roots:
        for path in _walk(root, AUDIO, cap=5000):
            found.setdefault(str(path), path)
    if base.is_dir():
        for folder in sorted(base.iterdir()):
            skip = folder.name.startswith(".") or folder.name.casefold() in _NOT_MUSIC
            if not folder.is_dir() or skip or folder.name.endswith(".egg-info") or folder.name == "music":
                continue
            for path in folder.iterdir():
                if path.is_file() and path.suffix.lower() in AUDIO:
                    found.setdefault(str(path), path)
    rows = []
    for key, path in sorted(found.items(), key=lambda item: item[1].name.casefold()):
        try:
            size = path.stat().st_size / 1e6
        except OSError:
            continue
        rows.append(dict(key=key, title=path.stem, meta=f"{path.parent.name}  {size:.1f} MB", path=key, kind="music"))
    return rows


def overlay_motion(path: Path, source: list, fps: float, folder: Path) -> tuple[list, list]:
    """Lay an overlay over the preview clip; returns plain and composited RGB uint8 frames.

    Transparent PNGs and videos use their alpha. Opaque videos use screen blending, the usual mode
    for light leaks and dust: light parts brighten the shot and black disappears.
    """
    import numpy as np

    from clipflow.application.editing.vfx_preview import rgb

    plain = [rgb(frame) for frame in source]
    height, width = plain[0].shape[:2]
    suffix = path.suffix.lower()
    if suffix == ".ass":
        return plain, _burn_subtitles(path, plain, fps, folder)
    layers = _overlay_frames(path, len(plain), width, height)
    treated = []
    for index, shot in enumerate(plain):
        layer = layers[index % len(layers)]
        base = shot.astype(np.float32) / 255
        if layer.shape[2] == 4:
            alpha = layer[:, :, 3:]
            mixed = layer[:, :, :3] * alpha + base * (1 - alpha)
        else:
            mixed = 1 - (1 - base) * (1 - layer)
        treated.append((mixed.clip(0, 1) * 255).round().astype(np.uint8))
    return plain, treated


def _overlay_frames(path: Path, count: int, width: int, height: int) -> list:
    """RGB or RGBA float frames covering ``width`` x ``height``; a still repeats."""
    import cv2
    import numpy as np

    def cover(image):
        scale = max(width / image.shape[1], height / image.shape[0])
        size = (max(width, round(image.shape[1] * scale)), max(height, round(image.shape[0] * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        top, left = (image.shape[0] - height) // 2, (image.shape[1] - width) // 2
        return image[top : top + height, left : left + width].astype(np.float32) / 255

    if path.suffix.lower() in VIDEO:
        import av

        frames = []
        try:
            with av.open(str(path)) as movie:
                stream = movie.streams.video[0]
                for frame in movie.decode(stream):
                    alpha = "a" in frame.format.name
                    frames.append(cover(frame.to_ndarray(format="rgba" if alpha else "rgb24")))
                    if len(frames) >= count:
                        break
        except (av.FFmpegError, OSError, IndexError) as error:
            raise ValueError(f"Cannot read this overlay: {error}") from error
        if not frames:
            raise ValueError("This overlay video has no frames.")
        return frames
    from clipflow.application.mcp.visual_assets import still

    try:
        image = np.asarray(still(path))
    except OSError as error:
        raise ValueError("Cannot read this overlay image.") from error
    return [cover(image)]


def _ass_time(text: str) -> float:
    hours, minutes, seconds = text.strip().split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _retime_ass(text: str) -> str:
    """Move the first subtitle to the start, so a three-second preview shows it."""
    lines = text.splitlines()
    starts = []
    for line in lines:
        if line.startswith("Dialogue:"):
            fields = line.split(",", 3)
            try:
                starts.append(_ass_time(fields[1]))
            except (IndexError, ValueError):
                continue
    if not starts:
        raise ValueError("This subtitle file has no Dialogue lines.")
    shift = min(starts) - 0.2  # A short lead shows the entry animation too.

    def stamp(seconds: float) -> str:
        seconds = max(0.0, seconds - shift)
        centis = round(seconds * 100)
        return f"{centis // 360000}:{centis // 6000 % 60:02d}:{centis // 100 % 60:02d}.{centis % 100:02d}"

    result = []
    for line in lines:
        if line.startswith("Dialogue:"):
            fields = line.split(",", 3)
            try:
                fields[1], fields[2] = stamp(_ass_time(fields[1])), stamp(_ass_time(fields[2]))
                line = ",".join(fields)
            except (IndexError, ValueError):
                pass
        result.append(line)
    return "\n".join(result) + "\n"


def _burn_subtitles(path: Path, plain: list, fps: float, folder: Path) -> list:
    """Render an .ass style with libass over the preview clip."""
    import subprocess

    import numpy as np

    height, width = plain[0].shape[:2]
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    work = folder / _name("ass", path.resolve(), path.stat().st_mtime_ns)
    work.mkdir(parents=True, exist_ok=True)
    (work / "preview.ass").write_text(_retime_ass(text), encoding="utf8")
    # A relative name keeps Windows drive colons out of the filter expression.
    command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", f"{fps:g}", "-i", "-", "-vf", "ass=preview.ass", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        done = subprocess.run(command, input=b"".join(frame.tobytes() for frame in plain), cwd=work,
                              capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"FFmpeg could not render the subtitles: {error}") from error
    size = width * height * 3
    if done.returncode or len(done.stdout) < size:
        raise ValueError("FFmpeg could not render the subtitles: "
                         + (done.stderr.decode(errors="replace").strip()[-200:] or "no output"))
    data = np.frombuffer(done.stdout, np.uint8)
    frames = [data[i * size : (i + 1) * size].reshape(height, width, 3).copy() for i in range(len(data) // size)]
    return (frames + plain[len(frames):])[: len(plain)]


def recipe_audio(base: Path, recipe: Path, folder: Path) -> Path:
    """Render a layered sound recipe the way an edit would play it, to a cached WAV.

    :raises ValueError: when a layer's sound is missing or the recipe is malformed.
    """
    from clipflow.application.editing.audio_timeline import _media, render_mix
    from clipflow.application.editing.sfx_recipes import _shift
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.contracts.audio_timeline import AudioTimeline

    data = json.loads(recipe.read_text(encoding="utf8"))
    target = folder / f"{_name('recipe', recipe.resolve(), recipe.stat().st_mtime_ns)}.wav"
    if target.is_file():
        return target
    events = [event for track in data.get("tracks", []) for event in track.get("events", [])]
    if not events:
        raise ValueError("This recipe has no sounds.")
    lead = max(0.0, -min(float(e["at"]) for e in events)) + 0.25
    tail = max(float(e["at"]) + float(e.get("duration") or 1) * 2 for e in events)
    duration = round(max(1.0, lead + tail + 0.75), 3)
    plan = AudioTimeline.model_validate(dict(duration=duration, tracks=_shift(data["tracks"], lead, duration,
                                                                               saving=False)))
    workspace = Workspace(base)
    try:
        sources = {event.path: _media(workspace, event.path, sfx=True)
                   for track in plan.tracks for event in track.events}
    except (OSError, ValueError) as error:
        raise ValueError(f"A layer of this recipe is missing: {error}") from error
    folder.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(target.stem + "-part.wav")
    staging.unlink(missing_ok=True)
    render_mix(plan, sources, staging)
    staging.replace(target)
    return target
