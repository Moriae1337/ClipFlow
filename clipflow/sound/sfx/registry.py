"""Search the sound folders and online libraries one request can use."""

import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from clipflow.core import project_folder
from clipflow.core.workspace import (
    AUDIO_SUFFIXES,
    SHARED_SFX,
    Workspace,
    shared_sfx_path,
    shared_sfx_root,
)


def _scan_error(error):
    """Prevent an incomplete scan from removing valid index entries."""
    raise error


def default_libraries(ws: Workspace):
    """Index the selected project folder first, then the shared library if available."""
    local, prefix = project_folder.local_media(ws.root, "sfx")
    folders = ([prefix] if local.is_dir() else []) + ([SHARED_SFX] if shared_sfx_root() else [])
    if not folders:
        raise ValueError("No sound library yet. Set a global folder or a project folder in the Live player's Settings.")
    return [LocalSFX(ws, [folder]) for folder in folders]


class LocalSFX:
    """Resolve and scan local sound folders for indexing."""

    def __init__(self, workspace: Workspace, folders: list[str]):
        self.workspace = workspace
        self.folders = folders

    def roots(self):
        """Resolve selected folders on each lookup, including shared library rebindings.

        Returns:
            `(prefix, root, folder)` rows; `prefix` is empty for workspace folders.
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

    def paths(self, *, check=None) -> list[str]:
        """Collect unique portable sound paths in stable order."""
        matches = set()
        for prefix, root, folder in self.roots():
            for base, dirs, files in os.walk(folder, onerror=_scan_error):
                if check:
                    check()
                parent = Path(base)
                dirs[:] = [d for d in dirs if not d.startswith(".sfx-stage-") and (parent / d).resolve() == parent / d]
                for filename in files:
                    if check:
                        check()
                    path = parent / filename
                    if path.suffix.lower() not in AUDIO_SUFFIXES or path.is_symlink() or not path.is_file():
                        continue
                    if prefix:
                        if path.resolve() == path:
                            matches.add(f"{prefix}/{path.relative_to(root).as_posix()}")
                    else:
                        matches.add(self.workspace.audio(str(path)).relative_to(root).as_posix())
        return sorted(matches, key=lambda p: (p.casefold(), p))


def _search_request(endpoint: str, field: str, query: str, page: int, limit: int, **params: object) -> Request:
    """Validate the page and phrase before handling network errors."""
    if page < 1 or not 1 <= limit <= 10:
        raise ValueError("Use page >= 1 and limit between 1 and 10")
    query = query.strip()
    if not query or len(query) > 200:
        raise ValueError("Use a search phrase of 1 to 200 characters")
    encoded = urlencode({field: query, "page": page, "page_size": limit, **params})
    return Request(f"{endpoint}?{encoded}", headers={"User-Agent": "ClipFlow/0.0.1 (SFX search)"})


def _read_page(request: Request) -> dict:
    """Read at most one megabyte of search results."""
    with urlopen(request, timeout=8) as response:
        return json.loads(response.read(1_000_000))


def _openverse(query: str, page: int, limit: int) -> tuple[list[dict], bool]:
    """Find sounds reported as CC0 and preserve their original listing."""
    request = _search_request(
        "https://api.openverse.org/v1/audio/", "q", query, page, limit, license="cc0"
    )
    try:
        data = _read_page(request)
        results = [
            {
                "provider": "openverse", "id": item["id"], "title": item["title"],
                "source": item.get("source"), "source_url": item["foreign_landing_url"],
                "creator": item.get("creator"), "duration_ms": item.get("duration"),
                "license": "cc0", "license_url": item.get("license_url"),
                "license_verified": False,
            }
            for item in data["results"]
            if item.get("license") == "cc0" and item.get("foreign_landing_url")
            and item.get("category") != "music"
        ]
        return results, page < data["page_count"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError("Openverse search failed. Local search is still available.") from exc


# Freesound reports licences as Creative Commons URLs.
_LICENSES = {
    "publicdomain/zero": "cc0",
    "licenses/by-nc": "cc-by-nc",
    "licenses/by/": "cc-by",
    "licenses/sampling+": "sampling+",
}


def _license(url: str) -> str:
    return next((name for part, name in _LICENSES.items() if part in url), "other")


def _freesound(query: str, page: int, limit: int) -> tuple[list[dict], bool]:
    """Return durations in milliseconds and keep the key out of provider errors."""
    key = os.environ.get("FREESOUND_API_KEY")
    if not key:
        raise ValueError("Freesound needs an API key: add it in the player's Settings.")
    request = _search_request(
        "https://freesound.org/apiv2/search/text/", "query", query, page, limit,
        fields="id,name,username,license,duration,url",
    )
    # Keep the key out of URLs and logs.
    request.add_header("Authorization", f"Token {key}")
    try:
        data = _read_page(request)
        results = [
            {
                "provider": "freesound", "id": item["id"], "title": item["name"],
                "source": "freesound", "source_url": item["url"], "creator": item.get("username"),
                "duration_ms": round(float(item["duration"]) * 1000) if item.get("duration") else None,
                "license": _license(str(item.get("license", ""))), "license_url": item.get("license"),
                "license_verified": False,
            }
            for item in data["results"]
            if item.get("url")
        ]
        return results[:limit], bool(data.get("next"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise RuntimeError("Freesound search failed. Check the key in Settings; local search is still "
                           "available.") from None


def search_online(name: str, query: str, page: int, limit: int) -> dict:
    """Search one external source without fallback or automatic downloads."""
    if name == "openverse":
        results, more = _openverse(query, page, limit)
    elif name == "freesound":
        results, more = _freesound(query, page, limit)
    else:
        raise ValueError("Unknown SFX provider. Choose openverse or freesound.")
    return {"results": results, "next_page": page + 1 if more else None}
