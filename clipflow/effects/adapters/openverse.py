"""Query Openverse audio metadata without downloading third-party media."""

import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen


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
