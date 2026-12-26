"""Search the sound folders and online libraries one request can use."""

import json
import os
from pathlib import Path
from typing import Optional, Protocol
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


def default_folders() -> list[str]:
    """List the project folder the user chose, then the shared library; either may be missing.

    Raises:
        ValueError: Neither exists.
    """
    chosen = project_folder.current()
    folders = ([chosen[0]] if chosen else []) + ([SHARED_SFX] if shared_sfx_root() else [])
    if not folders:
        raise ValueError("No sound library yet. Set a global folder or a project folder in the Live player's Settings.")
    return folders


def default_libraries(ws):
    """Keep independent indexes for the selected project folder and the shared library."""
    return [LocalSFX(ws, [folder]) for folder in default_folders()]


class LocalSFX:
    """Match all query words against portable sound paths."""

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

    def _matching_paths(self, query: str, check=None) -> list[str]:
        """Collect unique matching sound paths in stable order."""
        words = query.casefold().split()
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
                    if path.suffix.lower() not in AUDIO_SUFFIXES or path.is_symlink():
                        continue
                    relative = path.relative_to(root).as_posix()
                    if all(word in relative.casefold() for word in words) and path.is_file():
                        if prefix:
                            if path.resolve() == path:
                                matches.add(f"{prefix}/{relative}")
                        else:
                            matches.add(self.workspace.audio(str(path)).relative_to(root).as_posix())
        return sorted(matches, key=lambda p: (p.casefold(), p))

    @staticmethod
    def _rows(paths: list[str]) -> list[dict]:
        """Build portable local sound references."""
        return [
            {
                "provider": "local",
                "title": Path(path).stem,
                "path": path,
                "license": None,
            }
            for path in paths
        ]

    def search(
        self, query: str, page: int, limit: int
    ) -> tuple[list[dict], bool]:
        """Return one page of matching sound paths."""
        paths = self._matching_paths(query)
        start = (page - 1) * limit
        return (
            self._rows(paths[start:start + limit]),
            start + limit < len(paths),
        )

    def candidates(self, *, check=None) -> list[dict]:
        """Return every eligible sound for local ranking."""
        return self._rows(self._matching_paths("", check))


class OpenverseSFX:
    """Find sounds reported as CC0 and preserve their original listing."""

    def search(self, query: str, page: int, limit: int) -> tuple[list[dict], bool]:
        """Send only search parameters and return durations in milliseconds."""
        if not query or len(query) > 200:
            raise ValueError("Use a search phrase of 1 to 200 characters")
        params = urlencode({"q": query, "license": "cc0", "page": page, "page_size": limit})
        request = Request(
            "https://api.openverse.org/v1/audio/?" + params,
            headers={"User-Agent": "ClipFlow/0.0.1 (SFX search)"},
        )
        try:
            with urlopen(request, timeout=8) as response:
                data = json.loads(response.read(1_000_000))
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


class FreesoundSFX:
    """Find sounds on Freesound and keep each one's licence and author for attribution."""

    def __init__(self, api_key: str):
        self._key = api_key

    def search(self, query: str, page: int, limit: int) -> tuple[list[dict], bool]:
        """Send only search parameters and return durations in milliseconds.

        Raises:
            RuntimeError: On any network, key or response problem, without the key or the provider's text.
        """
        if not query or len(query) > 200:
            raise ValueError("Use a search phrase of 1 to 200 characters")
        params = urlencode({"query": query, "page": page, "page_size": limit,
                            "fields": "id,name,username,license,duration,url"})
        request = Request(
            "https://freesound.org/apiv2/search/text/?" + params,
            # The key travels in a header so it never lands in a URL or a log line.
            headers={"User-Agent": "ClipFlow/0.0.1 (SFX search)", "Authorization": f"Token {self._key}"},
        )
        try:
            with urlopen(request, timeout=8) as response:
                data = json.loads(response.read(1_000_000))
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


class SFXProvider(Protocol):
    """Return one page of candidates and whether another page is available."""

    def search(self, query: str, page: int, limit: int) -> tuple[list[dict], bool]:
        ...


def search_sfx(provider: SFXProvider, query: str, page: int, limit: int) -> dict:
    """Search a single selected provider with one-based pages."""
    if page < 1 or not 1 <= limit <= 10:
        raise ValueError("Use page >= 1 and limit between 1 and 10")
    results, more = provider.search(query.strip(), page, limit)
    return {"results": results, "next_page": page + 1 if more else None}


FREESOUND_KEY = "FREESOUND_API_KEY"


class SFXRegistry:
    """Search one named library: local folders, Openverse or Freesound."""

    def __init__(self, workspace: Workspace):
        self.workspace = workspace

    def describe(self) -> dict:
        """List every library; Freesound stays listed without a key, so the agent can say what is missing."""
        freesound = "ready" if os.environ.get(FREESOUND_KEY) else "missing_key"
        return {"providers": [{"name": "local", "status": "ready"}, {"name": "openverse", "status": "ready"},
                              {"name": "freesound", "status": freesound}]}

    def search(self, name: str, query: str, page: int, limit: int, *, folders: Optional[list[str]] = None) -> dict:
        """Search one named source without fallback or automatic downloads."""
        if name == "local":
            roots = default_folders() if folders is None else folders
            return search_sfx(LocalSFX(self.workspace, roots), query, page, limit)
        if name == "openverse":
            return search_sfx(OpenverseSFX(), query, page, limit)
        if name == "freesound":
            key = os.environ.get(FREESOUND_KEY)
            if not key:
                raise ValueError("Freesound needs an API key: add it in the player's Settings.")
            return search_sfx(FreesoundSFX(key), query, page, limit)
        raise ValueError("Unknown SFX provider. Choose local, openverse or freesound.")
