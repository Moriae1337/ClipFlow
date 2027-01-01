"""Keep API keys out of settings.json: in the system's credential store, else in a separate owner-only file.

The environment always wins, so CI, agents and existing setups keep working unchanged.
"""

import json
import os
import stat
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from threading import Lock
from urllib.parse import urlencode

from clipflow import __version__
from clipflow.core.files import write_json_atomic
from clipflow.core.project_folder import settings_file

SERVICE = "clipflow"
# variable, label, what it turns on
KEYS = (
    ("PIXABAY_API_KEY", "Pixabay", "Stock overlays, videos and images."),
    ("ELEVENLABS_API_KEY", "ElevenLabs", "Voice-over with ElevenLabs voices."),
    ("GEMINI_API_KEY", "Gemini", "Voice-over with Google's voices. Not the agent's own model."),
    ("FISH_API_KEY", "Fish Audio", "Voice-over with Fish Audio voices."),
    ("FREESOUND_API_KEY", "Freesound", "A huge library of sound effects. Check the licence before you publish."),
)
NAMES = {key: label for key, label, _ in KEYS}
# What the key is for, in a few words, so "Gemini" is not mistaken for the agent's own model.
USES = dict(PIXABAY_API_KEY="stock overlays, video, images", ELEVENLABS_API_KEY="voice-over (text to speech)",
            GEMINI_API_KEY="voice-over (text to speech)", FISH_API_KEY="voice-over (text to speech)",
            FREESOUND_API_KEY="sound effects library")
# Service: host, read-only path, header that takes the key and a field of a good answer.
_CHECKS = {
    "ELEVENLABS_API_KEY": ("api.elevenlabs.io", "/v2/voices?page_size=1", "xi-api-key", "voices"),
    "GEMINI_API_KEY": ("generativelanguage.googleapis.com", "/v1beta/models?pageSize=1", "x-goog-api-key", "models"),
    "FISH_API_KEY": ("api.fish.audio", "/wallet/self/api-credit", "Authorization", ""),
    "FREESOUND_API_KEY": ("freesound.org", "/apiv2/search/text/?query=rain&page_size=1", "Authorization", "results"),
    "PIXABAY_API_KEY": ("pixabay.com", "/api/videos/?per_page=3", "", "hits"),
    "openverse": ("api.openverse.org", "/v1/audio/?q=rain&page_size=1", "", "results"),
}
_applied: dict[str, str] = {}
_lock = Lock()


def file() -> Path:
    """Return the fallback file, beside settings.json so tests and portable setups move both."""
    return settings_file().parent / "secrets.json"


def _keyring():
    """Return the system credential store, or `None` without one (headless Linux, Docker, no package)."""
    try:
        import keyring
        from keyring.backends import fail

        store = keyring.get_keyring()
        if isinstance(store, fail.Keyring) or getattr(store, "priority", 0) <= 0:
            return None
        return keyring
    except Exception:
        return None


def store_name() -> str:
    """Return where a new key would go, in plain words."""
    store = _keyring()
    if store is None:
        return f"a file only you can read ({file()})"
    backend = type(store.get_keyring()).__module__.rsplit(".", 1)[-1]
    return dict(Windows="Windows Credential Manager", macOS="macOS Keychain",
                kwallet="KWallet").get(backend, "the system keyring")


def _checked_path() -> Path:
    path = file()
    if path.is_symlink():
        raise ValueError("The secrets file must be a regular file.")
    return path


def _read_file() -> dict[str, str]:
    path = _checked_path()
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Invalid secrets file.")
    return {k: v for k, v in data.items() if k in NAMES and isinstance(v, str) and v}


def _write_file(data: dict[str, str]) -> None:
    path = _checked_path()
    if not data:
        path.unlink(missing_ok=True)
        return
    write_json_atomic(path, dict(sorted(data.items())))
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)  # Owner only; on Windows the profile folder already is.


def _remove_file_key(key: str) -> None:
    data = _read_file()
    if data.pop(key, None) is not None:
        _write_file(data)


def get(key: str) -> tuple[str, str]:
    """Return a stored key and where it is.

    Returns:
        The key and `keyring` or `file`; both are empty when none is stored.
    """
    value, source = _lookup(key)
    return value, source if value else ""


def _lookup(key: str) -> tuple[str, str]:
    """Find a stored key, telling a failed read from an empty store.

    Returns:
        The key and `keyring` or `file`, or an empty key and `missing`, `not_visible` or `unavailable`.
    """
    store = _keyring()
    state = "not_visible" if os.name == "nt" else "missing"
    if store is not None:
        try:
            value = store.get_password(SERVICE, key)
        except Exception:
            state = "unavailable"
        else:
            if value:
                return value, "keyring"
    try:
        value = _read_file().get(key, "")
    except (OSError, ValueError):
        return "", "unavailable"
    return value, "file" if value else state


def save(key: str, value: str) -> str:
    """Store a key in the credential store, or in the owner-only file without one.

    Saving in the credential store removes any copy in the file.

    Returns:
        `keyring` or `file`.

    Raises:
        ValueError: The name is unknown, the key has spaces or is too long, or the secrets file is invalid.
    """
    if key not in NAMES:
        raise ValueError("Unknown key.")
    value = value.strip()
    if not value or len(value) > 4096 or any(c.isspace() for c in value):
        raise ValueError("Paste the key on its own, without spaces.")
    store = _keyring()
    if store is not None:
        try:
            store.set_password(SERVICE, key, value)
        except Exception:
            pass  # Fall back to the owner-only file.
        else:
            _remove_file_key(key)
            return "keyring"
    data = _read_file()
    data[key] = value
    _write_file(data)
    return "file"


def remove(key: str) -> None:
    """Forget a key in both places. A value set in the environment is not touched.

    Raises:
        ValueError: The name is unknown or the secrets file is invalid.
    """
    if key not in NAMES:
        raise ValueError("Unknown key.")
    store = _keyring()
    if store is not None:
        try:
            store.delete_password(SERVICE, key)
        except Exception:
            pass  # Nothing stored there.
    _remove_file_key(key)


def outside(environ: dict[str, str]) -> dict[str, str]:
    """Return the variables without the keys this process filled, for a program that reads them itself."""
    return {k: v for k, v in environ.items() if v != _applied.get(k)}


def refresh() -> dict[str, dict[str, str]]:
    """Fill unset key variables from the stores. Existing environment values always win.

    Returns:
        The `state` and `source` of each service, never a key.
    """
    services = {}
    with _lock:
        for key in NAMES:
            current = os.environ.get(key)
            if current and current != _applied.get(key):
                _applied.pop(key, None)
                value, source = current, "environment"
            else:
                value, source = _lookup(key)
                if value:
                    if value != current:
                        os.environ[key] = value
                    _applied[key] = value
                elif _applied.pop(key, None) is not None:
                    os.environ.pop(key, None)
            services[key.removesuffix("_API_KEY").lower()] = (
                dict(state="configured", source=source) if value else dict(state=source)
            )
    return services


def describe() -> list[dict]:
    """Return one row per service for the player, with only the last four characters of its key."""
    rows = []
    for key, label, purpose in KEYS:
        value, where = get(key)
        outside = "" if os.environ.get(key) == _applied.get(key) else os.environ.get(key, "")
        shown = outside or value
        rows.append(dict(key=key, label=label, purpose=purpose, use=USES[key], where=where, environment=bool(outside),
                         tail=shown[-4:] if len(shown) >= 8 else ""))
    return rows


def check(key: str) -> str:
    """Test a service with one read-only request, without following redirects.

    Args:
        key: Name of the key variable, or `openverse`, which needs no key.

    Returns:
        A message for the player that never contains the key or a raw error.
    """
    host, path, header, field = _CHECKS[key]
    headers = {"User-Agent": f"ClipFlow/{__version__}"}
    if key != "openverse":
        secret = os.getenv(key) or get(key)[0]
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
