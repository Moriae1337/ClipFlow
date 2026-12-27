"""Keep local paths in one user settings file; process and agent environments still take precedence."""

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional

from clipflow.core.files import write_json_atomic
from clipflow.core.project_folder import KEY as PROJECT_DIR
from clipflow.core.project_folder import settings_file

RESOLUTIONS = {720: "720p", 1080: "Full HD", 1440: "2K", 2160: "4K"}
PREVIEW_HEIGHTS = ("1080", "720", "480")
AUTO_FPS = 60
DEFAULT_ITERATIONS = 2
MAX_CRF = 51


def resolution_box(height: int) -> tuple[int, int]:
    """Return the landscape bounds of a resolution preset before fitting the footage."""
    return round(height * 16 / 9), height


FULL_HD = resolution_box(1080)

# key, group, label, kind, purpose (why it exists), impact (what stops working without it)
FIELDS = (
    ("CLIPFLOW_DATA_DIR", "Storage", "Global folder", "dir",
     "Choose a folder for shared media, models and cache.",
     "Not set. Each workspace keeps its own analysis and cache."),
    (PROJECT_DIR, "Storage", "Project folder", "dir",
     "The agent looks here first for this project's media and saves new files here.",
     "Not set. Only the global folder is used."),
    ("CLIPFLOW_LIBRARY_DIR", "Storage", "Media library", "dir",
     "Remembers analyzed videos, so nothing gets analyzed twice.",
     "All workspaces share one catalog."),
    ("CLIPFLOW_CACHE_DIR", "Storage", "Cache folder", "dir",
     "Choose where ClipFlow stores temporary data to speed up repeat edits.",
     "Each workspace keeps its own cache."),
    ("CLIPFLOW_MODELS_DIR", "Models", "Models folder", "dir",
     "Choose where to save new model downloads.",
     "Each workspace looks for its own models."),
    ("CLIPFLOW_CLAP_DIR", "Models", "Sound search (CLAP)", "dir",
     "Finds sounds by description, like 'heavy punch' or 'sword clash'.",
     "The agent can't find sounds by description."),
    ("CLIPFLOW_SAM_DIR", "Models", "Cut-out masks (SAM 2)", "dir",
     "Cuts people out of the background, for glow or text behind them.",
     "No cut-outs or effects behind people."),
    ("CLIPFLOW_BANDIT_DIR", "Models", "Audio split (Bandit)", "dir",
     "Splits sound into voice, music and effects.",
     "The agent can't pull the voice out of the original music."),
    ("CLIPFLOW_VFI_DIR", "Models", "Smooth slow motion", "dir",
     "Adds in-between frames, so slow motion stays smooth.",
     "Slow motion will look choppy."),
    ("CLIPFLOW_BLENDER_EXE", "Tools", "Blender", "file",
     "Create 3D titles, camera moves and physics simulations.",
     "No 3D scenes."),
    ("CLIPFLOW_NODE_EXE", "Tools", "Node.js", "file",
     "Runs on Node.js.",
     "No HyperFrames graphics."),
    ("CLIPFLOW_HYPERFRAMES_CLI", "Tools", "HyperFrames", "file",
     "Animated titles, logos and motion graphics. You can change the text later.",
     "No HyperFrames graphics."),
    ("CLIPFLOW_SAM_CACHE", "Options", "Reuse masks", "flag",
     "Reuses finished masks, so re-renders are faster.",
     ""),
    ("CLIPFLOW_MEMORY", "Options", "Agent Memory", "flag",
     "Open the file to edit rules for every project. Chat instructions take priority.",
     ""),
    ("CLIPFLOW_RESOLUTION", "Editing", "Default resolution", "choice",
     f"New edits keep the original shape. Auto uses up to {FULL_HD[1]}p.", ""),
    ("CLIPFLOW_FPS", "Editing", "Default frame rate", "choice",
     f"Choose frames per second for new edits. Auto follows the footage up to {AUTO_FPS} fps.", ""),
    ("CLIPFLOW_PREVIEW_QUALITY", "Editing", "Preview quality", "choice",
     "Lower the playback resolution for smoother viewing. Exports stay full quality.", ""),
    ("CLIPFLOW_EXPORT_DIR", "Editing", "Export folder", "dir",
     "Choose where Ctrl+S starts when you save a video.", "Live uses your Videos folder."),
    ("CLIPFLOW_VIDEO_CRF", "Editing", "Export quality", "choice",
     "Choose High for most videos. Lower numbers give more detail and larger files.", ""),
    ("CLIPFLOW_EDIT_CYCLES", "Agent", "Improvement rounds", "choice",
     "Choose how many times the agent revises a draft. More rounds take longer.", ""),
    ("CLIPFLOW_OPEN_LIVE", "General", "Open Live for a new edit", "choice",
     "Open Live automatically when the agent starts a new edit.", ""),
    ("CLIPFLOW_CUT_MARKERS", "Editing", "Cut markers", "choice",
     "Small ticks below the timeline mark cuts. Choose All cuts to also detect likely cuts in videos "
     "up to two minutes long when no cut list is available.", "Applies immediately in Live across all projects."),
)
KEYS = {f[0]: f for f in FIELDS}
# Suggested values of each "choice" setting and their labels; "" keeps the built-in default.
CHOICES = {
    "CLIPFLOW_RESOLUTION": (("", "Auto"), *((str(h), "4K" if h == 2160 else f"{h}p") for h in RESOLUTIONS)),
    "CLIPFLOW_FPS": (("", "Auto"), *((str(fps), f"{fps} fps") for fps in (24, 30, AUTO_FPS))),
    "CLIPFLOW_PREVIEW_QUALITY": (("", "Auto"), *((h, f"Up to {h}p") for h in PREVIEW_HEIGHTS)),
    "CLIPFLOW_VIDEO_CRF": (("", "17, high"), ("14", "14, highest, larger file"), ("21", "21, good, smaller file")),
    "CLIPFLOW_EDIT_CYCLES": (("", f"{DEFAULT_ITERATIONS} times"), ("0", "Only a final check"), ("1", "Once"), ("3", "3 times"),
                             ("4", "4 times")),
    "CLIPFLOW_OPEN_LIVE": (("", "On"), ("0", "Off")),
    "CLIPFLOW_CUT_MARKERS": (("", "Off (default)"), ("all", "All cuts"), ("exact", "Exact cuts only"), ("0", "Off")),
}
# Settings that also take a typed value, with the hint their field shows.
TYPED = {
    "CLIPFLOW_VIDEO_CRF": f"Pick one or type a number from 0 to {MAX_CRF}.",
}


def _choice(key: str, value: str) -> str:
    """Return the stored form of a suggested or typed value, or raise ValueError with a user-facing reason."""
    value = value.strip()
    if value in dict(CHOICES[key]):
        return value
    if key not in TYPED:
        raise ValueError(f"Choose one of {', '.join(name for name, _ in CHOICES[key] if name)}.")
    if not re.fullmatch("[0-9]{1,3}", value) or int(value) > MAX_CRF:
        raise ValueError(f"Type a whole number from 0 to {MAX_CRF}.")
    return str(int(value))


def chosen(key: str, value: str) -> str:
    """The usable form of a stored choice; a typo in the file counts as nothing chosen."""
    try:
        return _choice(key, value)
    except ValueError:
        return ""


def _choice_label(key: str, value: str) -> str:
    return dict(CHOICES[key]).get(value) or value


_MODEL_NAMES = {"CLIPFLOW_CLAP_DIR": "clap", "CLIPFLOW_SAM_DIR": "segmentation", "CLIPFLOW_VFI_DIR": "interpolation"}
_applied: set[str] = set()


def load() -> dict[str, str]:
    """Read known string values only. A broken file behaves like an empty one."""
    file = settings_file()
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
    if kind == "choice":
        return "ok"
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
    if kind == "choice":
        return _choice(key, value)
    target = Path(value).expanduser()
    if not target.is_absolute():
        example = "C:\\ClipFlow" if os.name == "nt" else str(Path.home() / "ClipFlow")
        raise ValueError(f"Use a full path such as {example}.")
    if kind == "file" and not target.is_file():
        raise ValueError("This file does not exist.")
    if kind == "dir" and target.exists() and not target.is_dir():
        raise ValueError("This is a file, not a folder.")
    if key in (PROJECT_DIR, "CLIPFLOW_EXPORT_DIR") and not target.is_dir():
        raise ValueError("This folder does not exist. Create it first.")
    return str(target)


def save(key: str, value: str) -> None:
    """Store or clear one value. Running agents keep their values until restarted."""
    value = validate(key, value)
    file = settings_file()
    if file.is_symlink():
        raise ValueError("Settings must be a regular file.")
    data = load()
    if value:
        data[key] = value
    else:
        data.pop(key, None)
    file.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(file, dict(sorted(data.items())))
    refresh()


def refresh() -> None:
    """Re-read the file into this process, replacing values it filled earlier; outside values still win."""
    for key in _applied:
        os.environ.pop(key, None)
    _applied.clear()
    apply()


def _codex_config() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"


def _toml(text: str) -> dict:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        import tomli as tomllib
    return tomllib.loads(text)


def _clipflow_server(servers: dict) -> Optional[str]:
    for name, server in servers.items():
        if isinstance(server, dict) and (name == "clipflow" or "clipflow-mcp" in str(server.get("command", ""))):
            return name
    return None


def agent_environment() -> dict[str, str]:
    """ClipFlow values that Codex passes to its MCP server, read from the Codex config."""
    try:
        servers = _toml(_codex_config().read_text(encoding="utf8")).get("mcp_servers", {})
    except (OSError, ValueError):
        return {}
    name = _clipflow_server(servers)
    env = (servers[name].get("env") or {}) if name else {}
    return {k: str(v) for k, v in env.items() if k in KEYS}


def _without_keys(text: str, name: str, keys: set[str]) -> Optional[str]:
    """The Codex config with `keys` dropped from the server's env, or None when its layout is unfamiliar.

    Handles `env = { ... }` on one line inside `[mcp_servers.<name>]` and an `[mcp_servers.<name>.env]`
    table. Everything else in the file stays byte for byte.
    """
    lines = text.splitlines(keepends=True)
    section = None
    out = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and not stripped.startswith("[["):
            section = stripped.strip("[]").strip()
        if section == f"mcp_servers.{name}" and re.match(r"\s*env\s*=\s*\{", line):
            try:
                env = _toml(line)["env"]
            except ValueError:
                return None
            kept = {k: v for k, v in env.items() if k not in keys}
            if kept:
                body = ", ".join(f"{k} = {json.dumps(str(v))}" for k, v in kept.items())
                line = f"env = {{ {body} }}\n"
            else:
                continue
        elif section == f"mcp_servers.{name}.env":
            match = re.match(r"\s*([A-Za-z0-9_]+)\s*=", line)
            if match and match.group(1) in keys:
                continue
        out.append(line)
    result = "".join(out)
    try:  # Only write a file that still parses and differs exactly in the dropped keys.
        expected, after = _toml(text), _toml(result)
        if after["mcp_servers"][name].get("env") == {}:
            after["mcp_servers"][name].pop("env")  # An emptied [..env] table.
        server = expected["mcp_servers"][name]
        env = {k: v for k, v in (server.get("env") or {}).items() if k not in keys}
        if env:
            server["env"] = env
        else:
            server.pop("env", None)
        return result if after == expected else None
    except (ValueError, KeyError):
        return None


def move_agent_values() -> dict:
    """Make this file the one place for ClipFlow settings: move values out of the Codex config.

    Each value is saved here, then dropped from the agent's config, which is first copied to
    `config.toml.clipflow-backup`. A value that fails validation, or that differs from one already saved
    here, stays where it is.

    Returns:
        `moved` and `kept` (key to reason) lists, and `backup` path or `""`.
    """
    config = _codex_config()
    text = config.read_text(encoding="utf8")
    servers = _toml(text).get("mcp_servers", {})
    name = _clipflow_server(servers)
    env = {k: str(v) for k, v in ((servers[name].get("env") or {}) if name else {}).items() if k in KEYS}
    saved, moved, kept = load(), [], {}
    for key, value in env.items():
        try:
            value = validate(key, value)
        except ValueError as error:
            kept[key] = str(error)
            continue
        if saved.get(key) and not _same_path(saved[key], value):
            kept[key] = f"This file already has {saved[key]}."
            continue
        moved.append((key, value))
    if name is None or not moved:
        return dict(moved=[], kept=kept, backup="")
    result = _without_keys(text, name, {key for key, _ in moved})
    if result is None:
        raise ValueError(f"The agent's config has an unusual layout; move these by hand: {config}")
    for key, value in moved:
        save(key, value)
    backup = config.with_name("config.toml.clipflow-backup")
    shutil.copy2(config, backup)
    tmp = config.with_name(config.name + ".clipflow-tmp")
    tmp.write_text(result, encoding="utf8", newline="")
    os.replace(tmp, config)
    return dict(moved=[key for key, _ in moved], kept=kept, backup=str(backup))


def _same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def _environment() -> dict[str, str]:
    """The variables a new ClipFlow command would see: outside values first, then this file."""
    merged = outside()
    apply(merged)
    return merged


def outside() -> dict[str, str]:
    """This process's variables without the ones filled from the file, for a program that reads the file itself."""
    return {k: v for k, v in os.environ.items() if k not in _applied}


def current(key: str) -> str:
    """The value a new ClipFlow command would use now, including edits saved in this process."""
    return _environment().get(key, "")


def _resolve(key: str, env: Mapping[str, str], base: Path) -> tuple[Optional[Path], bool]:
    """Where ClipFlow will look for this setting and whether it is configured at all."""
    from clipflow.core.paths import cache_root, data_root, model_directory

    value = env.get(key) or None
    if key in _MODEL_NAMES:
        return model_directory(value, base / ".clipflow-models" / _MODEL_NAMES[key], env), True
    if key == "CLIPFLOW_BANDIT_DIR":
        # Mirrors the adapter default without importing its runtime dependencies.
        legacy = Path(__file__).resolve().parents[2] / ".clipflow-models" / "bandit"
        return model_directory(value, legacy, env), True
    if key == "CLIPFLOW_LIBRARY_DIR":
        root = data_root(env)
        return (Path(value) if value else root / "library" if root else None), bool(value or root)
    if key == "CLIPFLOW_CACHE_DIR":
        return cache_root(env), bool(value or data_root(env))
    return (Path(value) if value else None), bool(value)


def _state(key: str, kind: str, env: Mapping[str, str], base: Path) -> tuple[str, str]:
    """ready, missing, off (not configured, feature unavailable) or builtin (works without setup)."""
    if kind == "flag":
        return ("off", "off") if env.get(key) == "0" else ("ready", "on")
    if kind == "choice":
        return "ready", _choice_label(key, chosen(key, env.get(key, "")))
    try:
        where, configured = _resolve(key, env, base)
    except (OSError, ValueError):
        return "missing", "invalid path"
    if where is None:
        return ("builtin", "") if key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR",
                                          "CLIPFLOW_MODELS_DIR", "CLIPFLOW_EXPORT_DIR", PROJECT_DIR) else ("off", "")
    if kind == "file":
        found = where.is_file()
    else:
        found = where.is_dir() and (key not in _MODEL_NAMES and key != "CLIPFLOW_BANDIT_DIR"
                                    or any(where.iterdir()))
    if found:
        return "ready", str(where)
    return ("missing" if configured or key in _MODEL_NAMES or key == "CLIPFLOW_BANDIT_DIR" else "off"), str(where)


CHECKOUT_MODELS = Path(__file__).resolve().parents[2] / ".clipflow-models"  # Older per-checkout models.
_DERIVED = {"CLIPFLOW_LIBRARY_DIR": "follows the global folder", "CLIPFLOW_CACHE_DIR": "follows the global folder"}


def _source(key: str, row: dict, env: Mapping[str, str]) -> str:
    """Where the value ClipFlow uses comes from, in plain words."""
    if row["environment"]:
        return "set in the environment"
    if row["value"]:
        return "saved here"
    if row["state"] == "builtin":
        return "built-in default"
    if key in _MODEL_NAMES or key == "CLIPFLOW_BANDIT_DIR":
        if env.get("CLIPFLOW_MODELS_DIR"):
            return "follows the models folder"
        return "follows the global folder" if env.get("CLIPFLOW_DATA_DIR") else "default folder"
    if key in _DERIVED and env.get("CLIPFLOW_DATA_DIR"):
        return _DERIVED[key]
    if row["kind"] in ("flag", "choice"):
        return "default"
    return ""


def _candidates(key: str, base: Path) -> list[Path]:
    """Places where a missing model often already sits, such as an older per-checkout folder."""
    if key == "CLIPFLOW_BANDIT_DIR":
        names = ["bandit"]
    elif key in _MODEL_NAMES:
        names = [_MODEL_NAMES[key]]
    else:
        return []
    roots = [base / ".clipflow-models", CHECKOUT_MODELS]
    return [root / name for root in dict.fromkeys(roots) for name in names]


def _health(key: str, row: dict, base: Path) -> None:
    """Add `health` (ready, attention, optional), a short `note` and an optional one-click `fix`."""
    flag = row["kind"] == "flag"
    row["used"] = row["where"] if row["state"] in ("ready", "missing") else ""
    row["fix"] = None
    if row["state"] in ("ready", "builtin"):
        row["health"] = "ready"
        row["note"] = "On." if flag else row["impact"] if row["state"] == "builtin" else ""
        return
    if row.get("agent") and row.get("agent_state") == "ready":
        # The agent works with its own value, so the feature is available; offer to share it.
        row["health"] = "ready"
        row["used"] = row["agent"]
        row["source"] = "the agent's config only"
        row["note"] = "Only the agent uses this path. Live doesn't see it yet."
        row["fix"] = dict(label="Move here", value=row["agent"], move=True)
        return
    if row["state"] == "missing":
        row["health"] = "attention"
        row["note"] = f"Not found in {row['where']}. {row['impact']}".strip()
        for place in _candidates(key, base):
            if place.is_dir() and any(place.iterdir()) and str(place) != row["where"]:
                row["fix"] = dict(label=f"Use the copy in {place}", value=str(place))
                break
        return
    row["health"] = "optional"
    row["note"] = "Off." if flag else (row["impact"] or "Not set.")


def describe(base: Optional[Path] = None) -> list[dict]:
    """Rows for the player: saved value, real availability, outside override and the agent's value."""
    base = Path(base or Path.cwd())
    saved = load()
    env = _environment()
    agent = agent_environment()
    agent_env = dict(env, **agent)
    rows = []
    for key, group, label, kind, purpose, impact in FIELDS:
        state, where = _state(key, kind, env, base)
        row: dict[str, Any] = dict(key=key, group=group, label=label, kind=kind, purpose=purpose, impact=impact,
                   value=saved.get(key, ""), state=state, where=where, status=_check(kind, saved.get(key, "")),
                   environment="" if key in _applied else os.environ.get(key, ""), agent=agent.get(key, ""))
        if row["agent"]:
            row["agent_state"] = _state(key, kind, agent_env, base)[0]
        if kind == "choice":
            row["options"] = CHOICES[key]
            row["chosen"] = chosen(key, env.get(key, ""))
            row["hint"] = TYPED.get(key, "")
        row["source"] = _source(key, row, env)
        _health(key, row, base)
        rows.append(row)
    return rows


# What a person turns on, built from the settings above: id, label, one line, settings, Python modules,
# the extra that installs them and the model profile that Download fetches.
FEATURES = (
    ("sound_search", "CLAP", "find sound effects by description", ("CLIPFLOW_CLAP_DIR",),
     ("torch", "transformers"), "clap", "clap"),
    ("masks", "SAM", "cut out people and objects", ("CLIPFLOW_SAM_DIR",), ("torch", "sam2"), None, "sam"),
    ("dialogue", "BANDIT", "separate voice from music", ("CLIPFLOW_BANDIT_DIR",), ("torch",), "bandit", "bandit"),
    ("slow_motion", "RIFE", "smooth slow motion", ("CLIPFLOW_VFI_DIR",), ("torch",),
     "interpolation", "rife"),
    ("titles", "HyperFrames", "motion graphics from HTML", ("CLIPFLOW_HYPERFRAMES_CLI", "CLIPFLOW_NODE_EXE"),
     (), None, None),
    ("scenes", "Blender", "3D scenes, depth and physics", ("CLIPFLOW_BLENDER_EXE",), (), None, None),
)
# Plain settings shown in each section of Live.
SECTIONS = dict(
    general=(("CLIPFLOW_DATA_DIR", False), (PROJECT_DIR, False), ("CLIPFLOW_OPEN_LIVE", False)),
    editing=(("CLIPFLOW_RESOLUTION", False), ("CLIPFLOW_FPS", False), ("CLIPFLOW_VIDEO_CRF", False),
             ("CLIPFLOW_PREVIEW_QUALITY", False), ("CLIPFLOW_EXPORT_DIR", False)),
    agent=(("CLIPFLOW_EDIT_CYCLES", False),),
)


def _installed(module: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _modules(profile: Optional[str], modules: tuple) -> tuple:
    """The Python modules a feature needs: ONNX Runtime, unless its model already runs on an installed PyTorch."""
    from clipflow.setup.exported import PROFILES, exported

    if profile not in PROFILES or not exported(profile) and all(_installed(module) for module in modules):
        return modules
    return ("onnxruntime",)


def features(rows: list[dict]) -> list[dict]:
    """One entry per feature with a single state and the next step.

    Args:
        rows: `describe` rows.

    Returns:
        Dicts with `id`, `label`, `line`, `keys`, `state` (ready, download, install, attention or
        setup), `health` (as rows), `note`, `profile` to download, `missing` Python modules, `model`
        and, for a downloaded one, its `removal` plan.
    """
    by_key = {row["key"]: row for row in rows}
    found = []
    for name, title, line, keys, modules, extra, profile in FEATURES:
        parts = [by_key[key] for key in keys]
        missing = [module for module in _modules(profile, modules) if not _installed(module)]
        if missing:
            state = "install"
            note = (f"Needs {', '.join(missing)} in ClipFlow's Python: uv sync --extra {extra}" if extra
                    else f"Needs {', '.join(missing)} in ClipFlow's Python.")
        elif all(part["health"] == "ready" for part in parts) and not _file_missing(profile, modules):
            state = "ready"
            note = next((part["note"] for part in parts if part.get("fix")), "")
        elif profile and not any(part.get("fix") for part in parts) and (
                _file_missing(profile, modules) or any(part["state"] == "missing" for part in parts)):
            state = "download"
            note = f"Not downloaded yet. It goes to {parts[0]['where']}."
        elif any(part["health"] == "attention" for part in parts):
            state = "attention"
            note = next(part["note"] for part in parts if part["health"] == "attention")
        else:
            state = "setup"
            note = next((part["impact"] for part in parts if part["health"] != "ready"), "")
        health = dict(ready="ready", attention="attention").get(state, "optional")
        found.append(dict(id=name, label=title, line=line, keys=list(keys), state=state, health=health, note=note,
                          profile=profile if state == "download" else None, missing=missing, model=profile,
                          removal=_removal(profile) if state == "ready" and not note else None,
                          group="local" if profile else "tool",  # Programs, not downloadable models.
                          purpose=""))
    return sorted(found + _keyless_features(), key=lambda f: ORDER.index(f["id"]) if f["id"] in ORDER else 99)


def _removal(profile: Optional[str]) -> Optional[dict]:
    from clipflow.setup import removal

    return removal.plan(profile) if profile else None


def _file_missing(profile: Optional[str], modules: tuple = ()) -> bool:
    """Whether a single-file model is absent although its folder exists, as when RIFE's folder holds only FILM."""
    from clipflow.setup.exported import exported

    if profile and exported(profile):
        return False
    if profile and not all(_installed(module) for module in modules):
        return True  # PyTorch weights alone cannot run.
    if profile == "rife":
        from clipflow.picture.rendering.enhance.interpolation import weights_file

        return not weights_file("rife").is_file()
    if profile not in ("sam", "bandit"):
        return False
    from clipflow.setup.weights import prepare_file

    return prepare_file(profile, fetch=False)["status"] != "present"


# Super-resolution models the agent may use at export; it compares them on the shot and picks one.
UPSCALE_MODELS = (
    ("anime", "AnimeVideo v3", "upscale drawn footage",
     "Makes anime and drawings bigger with clean lines. Fast, but can simplify faces."),
    ("general", "Real-ESRGAN", "upscale live action and CGI",
     "Makes live action, games and CGI bigger and sharper. Can smooth skin or shimmer."),
    ("realbasicvsr", "RealBasicVSR", "restore compressed footage",
     "Cleans up badly compressed video. The slowest one, and may make up texture."),
)


def _keyless_features() -> list[dict]:
    """Features with no setting of their own: models kept in shared caches and free online sources."""
    def entry(name, title, line, state, note, purpose, group="local", profile=None, missing=()):
        health = dict(ready="ready", attention="attention").get(state, "optional")
        return dict(id=name, label=title, line=line, keys=[], state=state, health=health, note=note,
                    profile=profile if state == "download" else None, missing=list(missing), group=group,
                    model=profile, removal=_removal(profile) if state == "ready" else None,
                    purpose=purpose)

    def model(name, title, line, purpose, modules, extra, profile=None, auto=""):
        missing = [module for module in _modules(profile, modules) if not _installed(module)]
        if missing:
            return entry(name, title, line, "install",
                         f"Needs {', '.join(missing)} in ClipFlow's Python: uv sync --extra {extra}", purpose,
                         missing=missing)
        if not profile:
            return entry(name, title, line, "ready", auto, purpose)
        from clipflow.setup.exported import exported
        from clipflow.setup.models import model_report

        # PyTorch weights alone cannot run.
        usable = all(_installed(module) for module in modules) or bool(exported(profile))
        present = usable and model_report(profile).get("status") == "present"
        return entry(name, title, line, "ready" if present else "download",
                     "" if present else "Not downloaded yet.", purpose, profile=profile)

    whisper = model("whisper", "Whisper", "speech to timed text",
                    "Turns speech into text, for finding lines. Works offline.", ("faster_whisper", "ctranslate2"), "whisper",
                    "whisper")
    demucs = model("demucs", "Demucs", "clean voice for single phrases",
                   "Cleans music and noise off the lines you keep, so you hear them over the song.", ("torch", "demucs"), "demucs", "demucs")
    film = model("film", "FILM", "slow motion for large movement",
                 "Like RIFE, but slower and often cleaner on big, fast moves.", ("torch",), "interpolation", "film")
    search = model("semantic", "MiniLM", "find visual effects by description",
                   "Ranks effects and overlays by the meaning of an English search, like 'soft golden glow'. Works offline.",
                   ("transformers", "sentence_transformers"), "semantic", "semantic")
    upscale = [model(f"upscale_{key}", title, line, purpose, ("torch",), "enhancement", f"upscale_{key}")
               for key, title, line, purpose in UPSCALE_MODELS]
    openverse = entry("openverse", "Openverse", "free sound effects (CC0)", "ready", "No key needed.",
                      "Free sound effects from the web. Check the licence before you publish.", group="online")
    return [whisper, demucs, film, *upscale, search, openverse]


# Card order in the player: sound, picture, graphics, then search and online sources.
ORDER = ("whisper", "sound_search", "dialogue", "demucs", "masks", "slow_motion", "film", "upscale_anime",
         "upscale_general", "upscale_realbasicvsr", "titles", "scenes", "semantic", "openverse")


def agent_status() -> dict:
    """Whether Codex starts ClipFlow's MCP server, and the settings its config sets differently from here."""
    config = _codex_config()
    try:
        connected = _clipflow_server(_toml(config.read_text(encoding="utf8")).get("mcp_servers", {})) is not None
    except (OSError, ValueError):
        connected = False
    return dict(connected=connected, config=str(config), values=sorted(agent_environment()))


def claude_status(folder: Optional[Path] = None) -> dict:
    """Whether Claude Code has ClipFlow's MCP server for this folder, a parent folder or every project."""
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home()) / ".claude.json"
    here = Path(folder or Path.cwd()).resolve()
    places = [here, *here.parents]

    def read(file):
        try:
            data = json.loads(file.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    user = read(config)
    projects = user.get("projects")
    names = {os.path.normcase(place) for place in places}
    entries = [user, *(value for key, value in (projects if isinstance(projects, dict) else {}).items()
                       if isinstance(value, dict) and os.path.normcase(Path(key)) in names),
               *(read(place / ".mcp.json") for place in places)]
    servers = [entry["mcpServers"] for entry in entries if isinstance(entry.get("mcpServers"), dict)]
    return dict(connected=any(_clipflow_server(found) is not None for found in servers))
