"""Register ClipFlow with MCP clients without replacing user-managed servers."""

import json
import logging
import os
import tomllib
from pathlib import Path

from clipflow.core.files import StagingDirectory, publish_new, write_json_atomic
from clipflow.setup.agents import claude_config, codex_config, has_clipflow


def _edit(path: Path, entry: dict, remove: bool) -> bool:
    """Add or remove the `clipflow` server of one client and leave everything else as it was.

    Returns:
        Whether the file changed. A server the user set up or edited stays.

    Raises:
        ValueError: The file is a link, is malformed or changed meanwhile.
    """
    if path.is_symlink():
        raise ValueError("Linked config")
    original = path.read_bytes() if path.exists() else None
    text = (original or b"").decode("utf-8-sig")
    toml = path.suffix == ".toml"
    key = "mcp_servers" if toml else "mcpServers"
    data = tomllib.loads(text) if toml else json.loads(text or "{}")
    if not isinstance(data, dict) or not isinstance(data.get(key, {}), dict):
        raise ValueError("Unsupported config")
    servers = data.setdefault(key, {})
    if remove:
        if servers.get("clipflow") != entry:
            return False
        del servers["clipflow"]
    elif "clipflow" in servers or has_clipflow(servers):
        return False
    else:
        servers["clipflow"] = entry

    if toml:
        block = ("\n[mcp_servers.clipflow]\n"
                 f"command = {json.dumps(entry['command'], ensure_ascii=False)}\n"
                 f"args = {json.dumps(entry['args'], ensure_ascii=False)}\n")
        updated = text.replace(block, "", 1) if remove else text + block
        parsed = tomllib.loads(updated)
        if not servers and key not in parsed:
            del data[key]
        if parsed != data:
            raise ValueError("Unsupported TOML layout")
    else:
        updated = json.dumps(data, ensure_ascii=False, indent=2) + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    with StagingDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        with open(staged, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
            stream.write(updated.encode("utf8"))
        if original is None:
            publish_new(staged, path)
        else:
            if path.read_bytes() != original:
                raise ValueError("Config changed during installation")
            os.replace(staged, path)
    return True


def add_server(path: Path, server: Path, workspace: Path) -> bool:
    """Add the `clipflow` server to one client's configuration file.

    Returns:
        Whether it was added. A ClipFlow server that is already there stays.

    Raises:
        OSError: The file could not be read or written.
        ValueError: The file is a link or malformed.
    """
    return _edit(path, {"command": str(server), "args": ["--workspace", str(workspace)]}, remove=False)


def configure(server: Path, workspace: Path, remove: bool) -> int:
    """Connect this installation to Codex, Claude Code and Gemini CLI, or disconnect it.

    Only entries this installation added are recorded and removed, so an upgrade respects the user's deletions.

    Returns:
        Exit code 0, or 1 when a client could not be configured.
    """
    if not server.is_absolute() or not server.is_file() or not workspace.is_absolute():
        return 1
    entry = {"command": str(server), "args": ["--workspace", str(workspace)]}
    profiles = (codex_config(), claude_config(), Path.home() / ".gemini/settings.json")
    state = server.parent / ".clipflow-mcp.json"
    owned = json.loads(state.read_bytes()) if state.exists() else {}
    failed = False
    for path in profiles:
        key = str(path)
        if remove != (key in owned):
            continue
        try:
            changed = _edit(path, owned.get(key, entry), remove)
            if remove:
                del owned[key]
            elif changed:
                owned[key] = entry
            if owned:
                write_json_atomic(state, owned)
            else:
                state.unlink(missing_ok=True)
        except (OSError, ValueError) as exc:
            logging.warning("Could not configure %s (%s)", path.name, type(exc).__name__)
            failed = True
    return int(failed)
