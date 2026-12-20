"""Keep local paths in one user settings file; process and agent environments still take precedence."""

import json
import os
import re
import shutil
from pathlib import Path
from typing import Mapping, MutableMapping, Optional

from clipflow.infrastructure.json_io import write_json_atomic

# key, group, label, kind, purpose (why it exists), impact (what stops working without it)
FIELDS = (
    ("CLIPFLOW_DATA_DIR", "Storage", "Data folder", "dir",
     "One place for everything heavy: the media catalog, caches and models. Set this first; "
     "the other folders follow it unless you override them.",
     "Catalog and caches stay inside each workspace."),
    ("CLIPFLOW_LIBRARY_DIR", "Storage", "Media library", "dir",
     "Remembers analyzed source videos (shots, faces, speech), so the same episode is never analyzed twice.",
     "Each workspace keeps its own catalog."),
    ("CLIPFLOW_CACHE_DIR", "Storage", "Cache", "dir",
     "Speeds up repeated analysis and previews. Safe to delete; ClipFlow rebuilds it.",
     "Caches stay inside each workspace."),
    ("CLIPFLOW_MODELS_DIR", "Models", "Models folder", "dir",
     "Shared folder for downloaded AI models. Each model below uses its own subfolder unless set separately.",
     "Models are looked up per workspace."),
    ("CLIPFLOW_CLAP_DIR", "Models", "Sound search (CLAP)", "dir",
     "Finds sound effects from a text description such as 'heavy punch' or 'sword clash' and ranks them by meaning.",
     "The agent cannot rank sound effects by description."),
    ("CLIPFLOW_SAM_DIR", "Models", "Cut-out masks (SAM 2)", "dir",
     "Separates a character from the background: glow behind a person, text behind a subject, local color.",
     "Masks, cut-outs and subject-aware effects are unavailable."),
    ("CLIPFLOW_BANDIT_DIR", "Models", "Audio split (Bandit)", "dir",
     "Splits a soundtrack into dialogue, music and effects, so a voice stays clear under new music.",
     "Dialogue cannot be separated from the original music."),
    ("CLIPFLOW_VFI_DIR", "Models", "Smooth slow motion", "dir",
     "RIFE or FILM models create in-between frames, so slowed shots stay smooth instead of stuttering.",
     "Slow motion repeats frames instead of creating new ones."),
    ("CLIPFLOW_BLENDER_EXE", "Tools", "Blender", "file",
     "Renders trusted 3D scenes that the agent can open and adjust: titles and objects passing behind "
     "characters, camera moves and parallax, rigged and deforming models, destruction and other physics, "
     "Geometry Nodes, Cycles lighting. Each scene runs only after you confirm it.",
     "Blender scenes are unavailable."),
    ("CLIPFLOW_NODE_EXE", "Tools", "Node.js", "file",
     "Runs HyperFrames.",
     "HyperFrames graphics are unavailable."),
    ("CLIPFLOW_HYPERFRAMES_CLI", "Tools", "HyperFrames", "file",
     "Renders HTML scenes built with GSAP, SVG, Canvas or Three.js into transparent layers: kinetic titles "
     "and lower thirds, animated logos and PNG or SVG elements, interface mockups, GLB models with camera "
     "moves, particles and shaders. A layer stays editable: change its text or timing and render it again. "
     "Needs Node.js.",
     "HyperFrames graphics are unavailable."),
    ("CLIPFLOW_SFX_CONFIG", "Library", "Sound sources", "file",
     "A TOML file listing where to search for sound effects: local folders and online libraries.",
     "Built-in sources are used: local files and Openverse."),
    ("CLIPFLOW_PREVIEW_VIDEO", "Library", "Effect preview video", "file",
     "A short clip the library plays effects and transitions on, so you see them on your kind of footage. "
     "The first three seconds are used; a transition cuts in the middle.",
     ""),
    ("CLIPFLOW_SAM_CACHE", "Options", "Reuse masks", "flag",
     "Keeps computed masks, so re-renders are much faster. Turn off (0) only to debug masks.",
     ""),
)
KEYS = {f[0]: f for f in FIELDS}
PREVIEW_VIDEO = "CLIPFLOW_PREVIEW_VIDEO"
_MODEL_NAMES = {"CLIPFLOW_CLAP_DIR": "clap", "CLIPFLOW_SAM_DIR": "segmentation", "CLIPFLOW_VFI_DIR": "interpolation"}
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
    except Exception:
        return {}
    name = _clipflow_server(servers)
    env = (servers[name].get("env") or {}) if name else {}
    return {k: str(v) for k, v in env.items() if k in KEYS}


def _without_keys(text: str, name: str, keys: set[str]) -> Optional[str]:
    """The Codex config with ``keys`` dropped from the server's env, or None when its layout is unfamiliar.

    Handles ``env = { ... }`` on one line inside ``[mcp_servers.<name>]`` and an ``[mcp_servers.<name>.env]``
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
            except Exception:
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
    except Exception:
        return None


def move_agent_values() -> dict:
    """Make this file the one place for ClipFlow settings: move values out of the Codex config.

    Each value is saved here, then dropped from the agent's config, which is first copied to
    ``config.toml.clipflow-backup``. A value that fails validation, or that differs from one already saved
    here, stays where it is.

    :returns: ``moved`` and ``kept`` (key to reason) lists, and ``backup`` path or ``""``.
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
    if not moved:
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
    merged = {k: v for k, v in os.environ.items() if k not in _applied}
    apply(merged)
    return merged


def current(key: str) -> str:
    """The value a new ClipFlow command would use now, including edits saved in this process."""
    return _environment().get(key, "")


def _resolve(key: str, env: Mapping[str, str], base: Path) -> tuple[Optional[Path], bool]:
    """Where ClipFlow will look for this setting and whether it is configured at all."""
    from clipflow.infrastructure.data_paths import cache_root, data_root
    from clipflow.infrastructure.model_paths import model_directory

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
    try:
        where, configured = _resolve(key, env, base)
    except (OSError, ValueError):
        return "missing", "invalid path"
    if where is None:
        return ("builtin", "") if key in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR",
                                          "CLIPFLOW_MODELS_DIR", "CLIPFLOW_SFX_CONFIG",
                                          PREVIEW_VIDEO) else ("off", "")
    if key == "CLIPFLOW_CAPCUT_BUILDER":
        found = (where / "scripts/manage_materials.py").is_file()
    elif kind == "file":
        found = where.is_file()
    else:
        found = where.is_dir() and (key not in _MODEL_NAMES and key != "CLIPFLOW_BANDIT_DIR"
                                    or any(where.iterdir()))
    if found:
        return "ready", str(where)
    return ("missing" if configured or key in _MODEL_NAMES or key == "CLIPFLOW_BANDIT_DIR" else "off"), str(where)


_CHECKOUT_MODELS = Path(__file__).resolve().parents[2] / ".clipflow-models"  # Older per-checkout models.
_DERIVED = {"CLIPFLOW_LIBRARY_DIR": "follows the data folder", "CLIPFLOW_CACHE_DIR": "follows the data folder"}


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
        return "follows the data folder" if env.get("CLIPFLOW_DATA_DIR") else "default folder"
    if key in _DERIVED and env.get("CLIPFLOW_DATA_DIR"):
        return _DERIVED[key]
    if row["kind"] == "flag":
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
    roots = [base / ".clipflow-models", _CHECKOUT_MODELS]
    return [root / name for root in dict.fromkeys(roots) for name in names]


def _health(key: str, row: dict, base: Path) -> None:
    """Add ``health`` (ready, attention, optional), a short ``note`` and an optional one-click ``fix``."""
    flag = row["kind"] == "flag"
    row["used"] = row["where"] if row["state"] in ("ready", "missing") else ""
    row["fix"] = None
    if row["state"] in ("ready", "builtin"):
        row["health"] = "ready"
        row["note"] = ("On." if flag else "Works without setup.") if row["state"] == "builtin" or flag else ""
        return
    if row.get("agent") and row.get("agent_state") == "ready":
        # The agent works with its own value, so the feature is available; offer to share it.
        row["health"] = "ready"
        row["used"] = row["agent"]
        row["source"] = "the agent's config only"
        row["note"] = "Only the agent's config has it, so commands and this player do not use it."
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
        row = dict(key=key, group=group, label=label, kind=kind, purpose=purpose, impact=impact,
                   value=saved.get(key, ""), state=state, where=where, status=_check(kind, saved.get(key, "")),
                   environment="" if key in _applied else os.environ.get(key, ""), agent=agent.get(key, ""))
        if row["agent"]:
            row["agent_state"] = _state(key, kind, agent_env, base)[0]
        row["source"] = _source(key, row, env)
        _health(key, row, base)
        rows.append(row)
    return rows


# What a person turns on, built from the settings above: id, label, one line, settings, Python modules,
# the extra that installs them and the model profile ``clipflow models fetch`` can download.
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
# Where each plain setting is shown; features hold the rest. Advanced ones appear only with "advanced" on.
SECTIONS = dict(
    storage=(("CLIPFLOW_DATA_DIR", False), ("CLIPFLOW_LIBRARY_DIR", True), ("CLIPFLOW_CACHE_DIR", True),
             ("CLIPFLOW_MODELS_DIR", True)),
    library=(("CLIPFLOW_SFX_CONFIG", False), (PREVIEW_VIDEO, False)),
    options=(("CLIPFLOW_SAM_CACHE", True),),
)


def _installed(module: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def features(rows: list[dict]) -> list[dict]:
    """One entry per feature with a single state and the next step.

    :param rows: :func:`describe` rows.
    :returns: Dicts with ``id``, ``label``, ``line``, ``keys``, ``state`` (ready, download, install, attention
        or setup), ``health`` (as rows), ``note``, ``profile`` and ``missing`` Python modules.
    """
    by_key = {row["key"]: row for row in rows}
    found = []
    for name, title, line, keys, modules, extra, profile in FEATURES:
        parts = [by_key[key] for key in keys]
        missing = [module for module in modules if not _installed(module)]
        if missing:
            state = "install"
            note = (f"Needs {', '.join(missing)} in ClipFlow's Python: uv sync --extra {extra}" if extra
                    else f"Needs {', '.join(missing)} in ClipFlow's Python.")
        elif all(part["health"] == "ready" for part in parts) and not _file_missing(profile):
            state = "ready"
            note = next((part["note"] for part in parts if part.get("fix")), "")
        elif profile and not any(part.get("fix") for part in parts) and (
                _file_missing(profile) or any(part["state"] == "missing" for part in parts)):
            state = "download"
            note = f"The model is not downloaded yet. Download saves it in {parts[0]['where']}."
        elif any(part["health"] == "attention" for part in parts):
            state = "attention"
            note = next(part["note"] for part in parts if part["health"] == "attention")
        else:
            state = "setup"
            note = next((part["impact"] for part in parts if part["health"] != "ready"), "")
        health = dict(ready="ready", attention="attention").get(state, "optional")
        found.append(dict(id=name, label=title, line=line, keys=list(keys), state=state, health=health, note=note,
                          profile=profile if state == "download" else None, missing=missing, group="local",
                          purpose=""))
    return sorted(found + _keyless_features(), key=lambda f: ORDER.index(f["id"]) if f["id"] in ORDER else 99)


def _file_missing(profile: Optional[str]) -> bool:
    """Whether a pinned single-file model (SAM, BandIt) is absent although its folder exists."""
    if profile not in ("sam", "bandit"):
        return False
    from clipflow.application.weights_setup import prepare_file

    return prepare_file(profile, fetch=False)["status"] != "present"


def _keyless_features() -> list[dict]:
    """Features with no setting of their own: models kept in shared caches and free online sources."""
    def entry(name, title, line, state, note, purpose, group="local", profile=None, missing=()):
        health = dict(ready="ready", attention="attention").get(state, "optional")
        return dict(id=name, label=title, line=line, keys=[], state=state, health=health, note=note,
                    profile=profile if state == "download" else None, missing=list(missing), group=group,
                    purpose=purpose)

    def model(name, title, line, purpose, modules, extra, profile=None, auto=""):
        missing = [module for module in modules if not _installed(module)]
        if missing:
            return entry(name, title, line, "install",
                         f"Needs {', '.join(missing)} in ClipFlow's Python: uv sync --extra {extra}", purpose,
                         missing=missing)
        if not profile:
            return entry(name, title, line, "ready", auto, purpose)
        from clipflow.application.model_setup import model_report

        present = model_report(profile).get("status") == "present"
        return entry(name, title, line, "ready" if present else "download",
                     "" if present else "The model is not downloaded yet.", purpose, profile=profile)

    whisper = model("whisper", "Whisper", "speech to timed text",
                    "Turns speech in your footage into timed text: subtitles, finding a line by what is said "
                    "and cutting on dialogue. Runs offline.", ("faster_whisper", "ctranslate2"), "whisper",
                    "whisper")
    demucs = model("demucs", "Demucs", "clean voice for single phrases",
                   "Pulls a voice out of music and noise for the phrases the agent keeps, so dialogue stays "
                   "clear under the song.", ("torch", "demucs"), "demucs", "demucs")
    film = model("film", "FILM", "slow motion for large movement",
                 "Google's in-between frame model. Slower than RIFE but often cleaner on fast, large movement; "
                 "the agent can compare both. Uses RIFE's folder.", ("torch",), "interpolation", "film")
    search = model("semantic", "MiniLM", "find scenes by description",
                   "Finds scenes in your library from a plain description, such as \"rain fight at night\", by "
                   "comparing it with the scene descriptions the agent wrote. Runs offline.",
                   ("transformers", "sentence_transformers"), "semantic", "semantic")
    openverse = entry("openverse", "Openverse", "free sound effects (CC0)", "ready", "Works without a key.",
                      "Searches free CC0 sound effects when the agent looks for a sound. Licences are shown with "
                      "each result; check them before publishing.", group="online")
    return [whisper, demucs, film, search, openverse]


# Card order in the player: sound, picture, graphics, then search and online sources.
ORDER = ("whisper", "sound_search", "dialogue", "demucs", "masks", "slow_motion", "film", "titles", "scenes",
         "semantic", "openverse")


def agent_status() -> dict:
    """Whether Codex starts ClipFlow's MCP server, and the settings its config sets differently from here."""
    config = _codex_config()
    try:
        connected = _clipflow_server(_toml(config.read_text(encoding="utf8")).get("mcp_servers", {})) is not None
    except Exception:
        connected = False
    return dict(connected=connected, config=str(config), values=sorted(agent_environment()))
