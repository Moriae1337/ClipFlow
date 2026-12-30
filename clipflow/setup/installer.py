"""Register the Windows bundle without replacing user-managed MCP servers."""

import json
import logging
import os
import tomllib
from pathlib import Path

from clipflow.core.files import StagingDirectory, publish_new, write_json_atomic
from clipflow.setup.agents import _clipflow_server, codex_config


def _edit(path: Path, entry: dict, remove: bool) -> bool:
    """Update an unambiguous client config and leave unrelated entries intact."""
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
    elif "clipflow" in servers or _clipflow_server(servers):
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


def configure(server: Path, workspace: Path, remove: bool) -> int:
    """Track only entries this installation added so upgrades respect deletions."""
    if not server.is_absolute() or not server.is_file() or not workspace.is_absolute():
        return 1
    entry = {"command": str(server), "args": ["--workspace", str(workspace)]}
    profiles = (
        codex_config(),
        Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home()) / ".claude.json",
        Path.home() / ".gemini/settings.json",
    )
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
