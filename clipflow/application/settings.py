"""Keep local paths in one user settings file; process and agent environments still take precedence."""

import json
import os
from pathlib import Path
from typing import MutableMapping, Optional

from clipflow.infrastructure.json_io import write_json_atomic

# key, group, label, kind, help
FIELDS = (
    ("CLIPFLOW_DATA_DIR", "Storage", "data folder", "dir",
     "Root for library, cache and models when those are not set separately."),
    ("CLIPFLOW_LIBRARY_DIR", "Storage", "library", "dir", "Media catalog databases. Default: data folder/library."),
    ("CLIPFLOW_CACHE_DIR", "Storage", "cache", "dir", "Analysis caches. Default: data folder/cache."),
    ("CLIPFLOW_MODELS_DIR", "Models", "models folder", "dir", "Shared model folder. Each model uses its own subfolder."),
    ("CLIPFLOW_CLAP_DIR", "Models", "sound search (CLAP)", "dir", "Model that finds sound effects by description."),
    ("CLIPFLOW_SAM_DIR", "Models", "segmentation (SAM 2)", "dir", "Model that cuts out people and objects for masks."),
    ("CLIPFLOW_BANDIT_DIR", "Models", "audio split (Bandit)", "dir", "Weights that separate speech, music and effects."),
    ("CLIPFLOW_VFI_DIR", "Models", "interpolation", "dir", "RIFE or FILM weights for smooth slow motion."),
    ("CLIPFLOW_BLENDER_EXE", "Tools", "Blender", "file", "blender.exe for 3D graphics and depth."),
    ("CLIPFLOW_NODE_EXE", "Tools", "Node.js", "file", "node.exe for HyperFrames typography."),
    ("CLIPFLOW_HYPERFRAMES_CLI", "Tools", "HyperFrames CLI", "file", "HyperFrames command script (.js, .mjs or .cjs)."),
    ("CLIPFLOW_CAPCUT_BUILDER", "Tools", "CapCut builder", "dir", "CapCut draft builder folder with scripts/."),
    ("CLIPFLOW_SFX_CONFIG", "Tools", "sound sources", "file", "TOML file with sound-effect sources."),
    ("CLIPFLOW_SAM_CACHE", "Options", "reuse masks", "flag", "1 reuses segmentation masks, 0 always recomputes."),
)
KEYS = {f[0]: f for f in FIELDS}
_applied: set[str] = set()


def path() -> Path:
    """Settings file. CLIPFLOW_SETTINGS lets tests and portable setups choose another file."""
    chosen = os.environ.get("CLIPFLOW_SETTINGS")
    return Path(chosen) if chosen else Path.home() / ".clipflow" / "settings.json"


def load() -> dict[str, str]:
    """Read known string values only. A broken file behaves like an empty one."""
    file = path()
    try:
        if file.is_symlink() or not file.is_file():
            return {}
        data = json.loads(file.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in KEYS and isinstance(v, str) and v}


def apply(environ: Optional[MutableMapping[str, str]] = None) -> list[str]:
    """Fill unset variables from the file. Existing environment values always win."""
    environ = os.environ if environ is None else environ
    added = []
    for key, value in load().items():
        if not environ.get(key):
            environ[key] = value
            added.append(key)
    if environ is os.environ:
        _applied.update(added)
    return added


def _check(kind: str, value: str) -> str:
    if not value:
        return "default"
    if kind == "flag":
        return "ok" if value in ("0", "1") else "invalid"
    target = Path(value).expanduser()
    if not target.is_absolute():
        return "not absolute"
    if kind == "file":
        return "ok" if target.is_file() else "missing"
    return "ok" if target.is_dir() else "missing"


def validate(key: str, value: str) -> str:
    """Return a cleaned value or raise ValueError with a user-facing reason."""
    if key not in KEYS:
        raise ValueError("Unknown setting.")
    value = value.strip().strip('"')
    kind = KEYS[key][3]
    if not value:
        return ""
    if kind == "flag":
        if value not in ("0", "1"):
            raise ValueError("Use 1 or 0.")
        return value
    target = Path(value).expanduser()
    if not target.is_absolute():
        raise ValueError("Use a full path such as C:\\ClipFlowData.")
    if kind == "file" and not target.is_file():
        raise ValueError("This file does not exist.")
    if kind == "dir" and target.exists() and not target.is_dir():
        raise ValueError("This is a file, not a folder.")
    return str(target)


def save(key: str, value: str) -> None:
    """Store or clear one value. Running agents keep their values until restarted."""
    value = validate(key, value)
    file = path()
    if file.is_symlink():
        raise ValueError("Settings must be a regular file.")
    data = load()
    if value:
        data[key] = value
    else:
        data.pop(key, None)
    file.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(file, dict(sorted(data.items())))


def agent_environment() -> dict[str, str]:
    """ClipFlow values that Codex passes to its MCP server, read from the Codex config."""
    config = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"
    try:
        try:
            import tomllib
        except ModuleNotFoundError:  # Python < 3.11
            import tomli as tomllib
        servers = tomllib.loads(config.read_text(encoding="utf8")).get("mcp_servers", {})
    except Exception:
        return {}
    for name, server in servers.items():
        if isinstance(server, dict) and (name == "clipflow" or "clipflow-mcp" in str(server.get("command", ""))):
            env = server.get("env") or {}
            return {k: str(v) for k, v in env.items() if k in KEYS}
    return {}


def describe() -> list[dict]:
    """Rows for the player: saved value, outside override, agent value and a simple status."""
    saved = load()
    agent = agent_environment()
    rows = []
    for key, group, label, kind, help_text in FIELDS:
        value = saved.get(key, "")
        outside = "" if key in _applied else os.environ.get(key, "")
        rows.append(dict(key=key, group=group, label=label, kind=kind, help=help_text, value=value,
                         status=_check(kind, value), environment=outside, agent=agent.get(key, "")))
    return rows
