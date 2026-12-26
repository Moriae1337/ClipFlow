"""Read-only service checks started by the user in Live."""

import json
import os
from http.client import HTTPException, HTTPSConnection
from urllib.parse import urlencode

from clipflow.setup import api_keys

_CHECKS = {
    "ELEVENLABS_API_KEY": ("api.elevenlabs.io", "/v2/voices?page_size=1", "xi-api-key", "voices"),
    "GEMINI_API_KEY": ("generativelanguage.googleapis.com", "/v1beta/models?pageSize=1", "x-goog-api-key", "models"),
    "FISH_API_KEY": ("api.fish.audio", "/wallet/self/api-credit", "Authorization", ""),
    "FREESOUND_API_KEY": ("freesound.org", "/apiv2/search/text/?query=rain&page_size=1", "Authorization", "results"),
    "PIXABAY_API_KEY": ("pixabay.com", "/api/videos/?per_page=3", "", "hits"),
    "openverse": ("api.openverse.org", "/v1/audio/?q=rain&page_size=1", "", "results"),
}


def check(key: str) -> str:
    """Send a single request to the selected provider without redirects or raw errors."""
    host, path, header, field = _CHECKS[key]
    headers = {"User-Agent": "ClipFlow/1.0"}
    if key != "openverse":
        secret = os.getenv(key) or api_keys.get(key)[0]
        if not secret or not secret.isascii() or not secret.isprintable():
            return "Save a valid key first."
        if header:
            prefix = {"FISH_API_KEY": "Bearer ", "FREESOUND_API_KEY": "Token "}.get(key, "")
            headers[header] = prefix + secret
        else:
            path += "&" + urlencode({"key": secret})
    client = HTTPSConnection(host, timeout=8)
    try:
        client.request("GET", path, headers=headers)
        response = client.getresponse()
        if response.status == 429:
            return "Request limit reached. Try again later."
        if response.status in (400, 401, 403):
            return "Access denied. Check your key and permissions."
        if response.status == 200:
            data = json.loads(response.read(512001))
            if isinstance(data, dict) and (not field or field in data) and "error" not in data:
                return "Connection successful."
        return "Could not verify access. Try again later."
    except (OSError, HTTPException, ValueError):
        return "Could not reach the service. Check your connection."
    finally:
        client.close()
