"""Read local MCP client configurations without connecting to the servers."""

import json
import os
import re
from collections.abc import Container
from pathlib import Path
from typing import Optional


def codex_config() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"


def _toml(text: str) -> dict:
    import tomllib

    return tomllib.loads(text)


def _clipflow_server(servers: dict) -> Optional[str]:
    if not isinstance(servers, dict):
        return None
    for name, server in servers.items():
        if isinstance(server, dict) and (name == "clipflow" or "clipflow-mcp" in str(server.get("command", ""))):
            return name
    return None


def codex_values(text: str, keys: Container[str]) -> tuple[Optional[str], dict[str, str]]:
    """Return the MCP server name and the ClipFlow settings Codex passes to it."""
    servers = _toml(text).get("mcp_servers", {})
    name = _clipflow_server(servers)
    env = (servers[name].get("env") or {}) if name else {}
    return name, {k: str(v) for k, v in env.items() if k in keys} if isinstance(env, dict) else {}


def read_codex(config: Path, keys: Container[str]) -> tuple[Optional[str], dict[str, str]]:
    """Return empty overrides for an unavailable or malformed Codex config."""
    try:
        return codex_values(config.read_text(encoding="utf8"), keys)
    except (OSError, ValueError):
        return None, {}


def without_keys(text: str, name: str, keys: set[str]) -> Optional[str]:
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


def codex_status(keys: Container[str]) -> dict:
    """Return the Codex config path, server presence and names of recognized overrides."""
    config = codex_config()
    name, env = read_codex(config, keys)
    return dict(connected=name is not None, config=str(config), values=sorted(env))


def _client_config(file: Path) -> dict:
    """Read an optional JSON client configuration without exposing its contents."""
    try:
        data = json.loads(file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def claude_status(folder: Optional[Path] = None) -> dict:
    """Whether Claude Code has ClipFlow's MCP server for this folder, a parent folder or every project."""
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home()) / ".claude.json"
    here = Path(folder or Path.cwd()).resolve()
    places = [here, *here.parents]

    user = _client_config(config)
    projects = user.get("projects")
    names = {os.path.normcase(place) for place in places}
    entries = [user, *(value for key, value in (projects if isinstance(projects, dict) else {}).items()
                       if isinstance(value, dict) and os.path.normcase(Path(key)) in names),
               *(_client_config(place / ".mcp.json") for place in places)]
    servers = [entry["mcpServers"] for entry in entries if isinstance(entry.get("mcpServers"), dict)]
    return dict(connected=any(_clipflow_server(found) is not None for found in servers))


def gemini_status(folder: Optional[Path] = None) -> dict:
    """Find enabled ClipFlow entries in Antigravity and Gemini CLI configurations."""
    here = Path(folder or Path.cwd()).resolve()
    home = Path.home() / ".gemini"
    paths = [home / "config/mcp_config.json", home / "antigravity/mcp_config.json", home / "settings.json"]
    for place in (here, *here.parents):
        paths.extend((place / ".agents/mcp_config.json", place / ".gemini/settings.json"))
    for path in paths:
        servers = _client_config(path).get("mcpServers")
        if not isinstance(servers, dict):
            continue
        for name, server in servers.items():
            if _clipflow_server({name: server}) is None or server.get("disabled"):
                continue
            if "clipflow.interfaces.mcp_server" in str(server.get("args")):
                continue
            if any(isinstance(server.get(key), str) and server[key].strip()
                   for key in ("command", "url", "serverUrl", "httpUrl")):
                return dict(connected=True)
    return dict(connected=False)
