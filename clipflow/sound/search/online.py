"""Search online sound libraries by description, without downloading anything."""

import json
import os
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from clipflow import __version__


def _search_request(endpoint: str, field: str, query: str, page: int, limit: int, **params: object) -> Request:
    """Build a search request before any network error can happen.

    Raises:
        ValueError: The page, limit or phrase is out of range.
    """
    if page < 1 or not 1 <= limit <= 10:
        raise ValueError("Use page >= 1 and limit between 1 and 10")
    query = query.strip()
    if not query or len(query) > 200:
        raise ValueError("Use a search phrase of 1 to 200 characters")
    encoded = urlencode({field: query, "page": page, "page_size": limit, **params})
    return Request(f"{endpoint}?{encoded}", headers={"User-Agent": f"ClipFlow/{__version__} (SFX search)"})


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
    """Return the short name of a Creative Commons address."""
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
    """Search one online library, without falling back to another or downloading anything.

    Args:
        name: `openverse` or `freesound`.
        query: English description.
        page: Page number from 1.
        limit: Results per page, up to 10.

    Returns:
        `results` with their licences and the `next_page`, or `None` on the last one.

    Raises:
        ValueError: The request is invalid or the Freesound key is missing.
        RuntimeError: The service failed.
    """
    if name == "openverse":
        results, more = _openverse(query, page, limit)
    elif name == "freesound":
        results, more = _freesound(query, page, limit)
    else:
        raise ValueError("Unknown SFX provider. Choose openverse or freesound.")
    return {"results": results, "next_page": page + 1 if more else None}
