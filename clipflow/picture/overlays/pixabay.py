"""Search, preview and import individual Pixabay videos on explicit request."""

import json
import os
import re
import shutil
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from threading import Lock
from time import time
from urllib.parse import urlencode

from clipflow.core.files import StagingDirectory, digest_json, direct, file_digest, write_json_atomic
from clipflow.core.project_folder import save_location
from clipflow.core.workspace import Workspace
from clipflow.picture.overlays.files import inspect_overlay

_LOCK = Lock()
_MEDIA_LOCK = Lock()
_VIDEO_ID = re.compile(r"[1-9][0-9]{0,17}")
_QUALITIES = ("large", "medium", "small", "tiny")
_TTL = 24 * 60 * 60
_MAX_BYTES = 1_000_000


def _fresh(path: Path) -> bool:
    """Whether a cached reply is under a day old, allowing a file time slightly ahead of the clock."""
    return path.is_file() and -1 <= time() - path.stat().st_mtime < _TTL


def _request(key: str, params: dict) -> dict:
    """Keep credentials on the fixed HTTPS origin and out of error reports."""
    connection = HTTPSConnection("pixabay.com", timeout=8)
    try:
        connection.request("GET", "/api/videos/?" + urlencode({**params, "key": key}))
        response = connection.getresponse()
        if response.status == 429:
            raise RuntimeError("Pixabay rate limit reached. Try again later.")
        if response.status != 200:
            raise RuntimeError(f"Pixabay search failed (HTTP {response.status})")
        raw = response.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError
        return json.loads(raw)
    except (HTTPException, OSError, ValueError, RecursionError):
        raise RuntimeError("Pixabay search failed. Check connectivity and API configuration.") from None
    finally:
        connection.close()


def _results(data: dict, page: int, limit: int) -> dict:
    """Expose attribution and available video sizes without direct media URLs."""
    results = []
    for item in data["hits"][:limit]:
        identifier = int(item["id"])
        sizes = {}
        for name in _QUALITIES:
            video = item["videos"].get(name)
            if video and video.get("url") and video["size"] > 0:
                sizes[name] = {"width": int(video["width"]), "height": int(video["height"]),
                               "bytes": int(video["size"])}
        if not sizes:
            continue
        results.append({
            "provider": "pixabay", "asset_id": f"pixabay:{identifier}", "kind": "video",
            "source_url": f"https://pixabay.com/videos/id-{identifier}/",
            "creator": str(item["user"]), "title": str(item["tags"]),
            "duration_seconds": int(item["duration"]), "variants": sizes,
            "license_url": "https://pixabay.com/service/terms/", "license_verified": False,
        })
    return {"results": results, "next_page": page + 1 if page * limit < data["totalHits"] else None}


def _display_title(title: str, key: str) -> str:
    """Build a short library name from the ordered Pixabay tags in `title`."""
    colors = {"blue", "cyan", "gold", "green", "orange", "pink", "purple", "red", "silver", "yellow"}
    generic = {"abstract", "animation", "background", "black", "loop", "overlay", "video", "wallpaper"}
    tags = " ".join(title.split())[:400].lower().split(",") if title.isprintable() else []
    words: list[str] = []
    color = ""
    for tag in tags:
        tag = tag.strip()
        if tag in colors:
            color = color or tag
        elif tag not in generic and len(words) < 2 and re.fullmatch(r"[\w -]{1,28}", tag):
            words.extend(tag.split())
    if words:
        return " ".join([color, *words[:3]]).strip().title()
    return f"Pixabay {key}"


def _download(url: str, variant: dict, destination: Path) -> None:
    """Stream one declared MP4 from the fixed CDN without credentials or redirects."""
    match = re.fullmatch(r"https://cdn\.pixabay\.com(/video(?:s)?/[A-Za-z0-9_/-]+\.mp4)", url)
    if not match:
        raise ValueError("Expected a Pixabay CDN video URL")
    declared = variant["bytes"]
    if not 0 < declared <= 1024**3:
        raise ValueError("Expected a video up to 1 GiB")
    # The API filesize is approximate (live CDN files were 97-129 bytes smaller), so it only
    # bounds the download; Content-Length, when sent, must match the received bytes exactly.
    slack = max(64 * 1024, declared // 100)
    connection = HTTPSConnection("cdn.pixabay.com", timeout=20)
    try:
        connection.request("GET", match[1])
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Pixabay video failed (HTTP {response.status})")
        header = response.getheader("Content-Length")
        expected = int(header) if isinstance(header, str) and header.isdigit() else None
        if expected is not None and abs(expected - declared) > slack:
            raise ValueError("Pixabay video size differs from declared size")
        received = 0
        with destination.open("xb") as output:
            while block := response.read(1024 * 1024):
                received += len(block)
                if received > min(declared + slack, 1024**3):
                    raise ValueError("Pixabay video exceeds declared size")
                output.write(block)
        if (expected is not None and received != expected) or received < declared - slack:
            raise ValueError("Incomplete Pixabay video")
    finally:
        connection.close()

    import av

    with av.open(str(destination), format="mov", options={"protocol_whitelist": "file"}) as media:
        frame = next(media.decode(video=0), None) if media.streams.video else None
        if frame is None or (frame.width, frame.height) != (variant["width"], variant["height"]):
            raise ValueError("Pixabay video does not match selected dimensions")


def search_online(workspace: Workspace, provider: str, query: str, page: int, limit: int) -> dict:
    """Keep network access outside the local search route."""
    if provider != "pixabay":
        raise ValueError("Expected online overlay provider pixabay")
    return PixabayOverlays(workspace).search(query, page, limit)


def online_asset(workspace: Workspace, asset_id: str) -> "tuple[PixabayOverlays, str]":
    """Return the provider and the video number of a `pixabay:<video ID>`."""
    provider, _, key = asset_id.partition(":")
    if provider != "pixabay" or not key:
        raise ValueError("Expected pixabay:<video ID>")
    return PixabayOverlays(workspace), key


class PixabayOverlays:
    """Cache normalized search responses for 24 hours in the active workspace."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def search(self, query: str, page: int, limit: int) -> dict:
        """Send a short visual description only, never a project path."""
        query = query.strip()
        if (not re.fullmatch(r"[\w ,'-]{1,100}", query) or not any(c.isalpha() for c in query)
                or page < 1 or not 3 <= limit <= 10):
            raise ValueError("Use a plain description (1-100 characters), page >= 1 and limit 3-10")
        key = os.environ.get("PIXABAY_API_KEY", "").strip()
        if not key:
            raise ValueError("Set PIXABAY_API_KEY to search Pixabay")
        params = {"q": query, "page": page, "per_page": limit, "safesearch": "true"}
        folder = self.workspace.root / "output" / "mcp" / "pixabay_search"
        path = self.workspace.contained(folder / (digest_json(params) + ".json"))
        with _LOCK:
            if _fresh(path):
                result = json.loads(path.read_text(encoding="utf-8"))
            else:
                try:
                    result = _results(_request(key, params), page, limit)
                except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
                    raise RuntimeError("Invalid Pixabay search response") from None
                if key in json.dumps(result, ensure_ascii=False):
                    raise RuntimeError("Invalid Pixabay search response")
                write_json_atomic(path, result)
            return result

    def lookup(self, key: str) -> dict:
        """Resolve exactly one provider ID, retaining CDN links only in the private cache."""
        if not _VIDEO_ID.fullmatch(key):
            raise ValueError("Expected a numeric Pixabay video ID")
        token = os.environ.get("PIXABAY_API_KEY", "").strip()
        if not token:
            raise ValueError("Set PIXABAY_API_KEY to access Pixabay")
        cache = self.workspace.contained(self.workspace.root / "output" / "mcp" / "pixabay_ids" / f"{key}.json")
        if _fresh(cache):
            item = json.loads(cache.read_text(encoding="utf-8"))
        else:
            data = _request(token, {"id": key, "safesearch": "true"})
            try:
                item = _results(data, 1, 1)["results"][0]
                item["urls"] = {q: data["hits"][0]["videos"][q]["url"] for q in item["variants"]}
            except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError):
                raise ValueError("No usable Pixabay video for this ID") from None
            if token in json.dumps(item, ensure_ascii=False):
                raise ValueError("Invalid Pixabay response")
            if item["asset_id"] == f"pixabay:{key}":
                write_json_atomic(cache, item)
        if item["asset_id"] != f"pixabay:{key}":
            raise ValueError("Pixabay ID mismatch")
        return item

    def _folder(self, key: str, quality: str, preview: bool) -> Path:
        if not _VIDEO_ID.fullmatch(key) or quality not in _QUALITIES:
            raise ValueError("Expected a numeric Pixabay ID and tiny, small, medium or large")
        if not preview:
            return direct(save_location(self.workspace.root, "overlays")[0] / "pixabay" / f"{key}-{quality}")
        return self.workspace.direct(self.workspace.root / "output/mcp/pixabay_previews" / f"{key}-{quality}")

    def _reference(self, path: Path) -> str:
        """Name an imported file by its library and a preview by its workspace path."""
        if path.is_relative_to(self.workspace.root / "output/mcp/pixabay_previews"):
            return path.relative_to(self.workspace.root).as_posix()
        root, prefix = save_location(self.workspace.root, "overlays")
        return f"{prefix}/{path.relative_to(root).as_posix()}"

    def _verified(self, folder: Path, key: str, quality: str) -> dict:
        """Require the exact ID, quality and digest before reusing bytes."""
        video = direct(folder / "clip.mp4")
        metadata = direct(folder / "source.json")
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if (record["asset_id"] != f"pixabay:{key}" or record["quality"] != quality
                or not isinstance(record.get("display_title"), str) or not record["display_title"].strip()
                or record["sha256"] != file_digest(video)):
            raise ValueError("Pixabay file or metadata changed. Existing files preserved.")
        return {**record, "path": self._reference(video), "metadata_path": self._reference(metadata)}

    def _save(self, key: str, quality: str, item: dict, *, preview: bool) -> dict:
        """Publish a complete video and its origin together, promoting a matching preview."""
        target = self._folder(key, quality, preview)
        cached = target if preview else self._folder(key, quality, True)
        target.parent.mkdir(parents=True, exist_ok=True)
        if cached.exists():
            record = self._verified(cached, key, quality)
            if record["variant"] != item["variants"][quality]:
                raise ValueError("Pixabay variant changed since preview")
            if preview:
                return record
            try:
                cached.rename(target)
            except OSError:  # the library may be on another disk
                with StagingDirectory(dir=target.parent) as staging:
                    shutil.copytree(cached, Path(staging) / "asset").rename(target)
        else:
            with StagingDirectory(dir=target.parent) as staging:
                bundle = Path(staging) / "asset"
                bundle.mkdir()
                # Local discovery walks overlays recursively, including staging directories.
                video = bundle / "clip.part"
                variant = item["variants"][quality]
                _download(item["urls"][quality], variant, video)
                record = {k: v for k, v in item.items() if k not in ("urls", "variants")}
                record.update(variant=variant, quality=quality, sha256=file_digest(video))
                record["display_title"] = _display_title(record["title"], key)
                write_json_atomic(bundle / "source.json", record)
                video.rename(bundle / "clip.mp4")
                bundle.rename(target)
        return self._verified(target, key, quality)

    def inspect(self, key: str, frames: int = 6) -> dict:
        """Sample the smallest available video using the local overlay inspector."""
        if not 1 <= frames <= 16:
            raise ValueError("Expected 1 to 16 frames")
        with _MEDIA_LOCK:
            item = self.lookup(key)
            quality = min(item["variants"], key=lambda q: item["variants"][q]["bytes"])
            try:
                imported = self._folder(key, quality, False)
            except ValueError:  # a preview needs no library
                imported = None
            record = (self._verified(imported, key, quality) if imported and imported.exists()
                      else self._save(key, quality, item, preview=True))
            result = inspect_overlay(self.workspace, record["path"], frames)
            result.pop("path")
            return {**result, **{k: record[k] for k in ("asset_id", "quality", "creator", "source_url", "variant")}}

    def import_asset(self, key: str, quality: str) -> dict:
        """Reuse a verified local import before requesting a specific remote size."""
        with _MEDIA_LOCK:
            target = self._folder(key, quality, False)
            if target.exists():
                return self._verified(target, key, quality)
            item = self.lookup(key)
            if quality not in item["variants"]:
                raise ValueError(f"Available sizes: {list(item['variants'])}")
            return self._save(key, quality, item, preview=False)
