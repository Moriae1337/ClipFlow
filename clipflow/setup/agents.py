"""See which agents are connected to ClipFlow and put its skills and instructions into a video project."""

import json
import os
import tomllib
from hashlib import sha256
from pathlib import Path

from clipflow.core.files import file_lock, write_json_atomic
from clipflow.core.workspace import Workspace

SOURCE = Path(__file__).resolve().parents[2]
RECORD = Path(".agents/skills/.clipflow.json")
FOLDERS = (".agents/skills", ".claude/skills")
INSTRUCTIONS = Path(__file__).with_name("project-agents.md")
INDEX = Path(__file__).with_name("INDEX.md")
PERFORMANCE = ".agents/skills/clipflow-performance/SKILL.md"


def connected(folder: Path) -> dict[str, bool]:
    """Return whether Codex, Claude Code and Gemini have ClipFlow's MCP server for this folder."""
    return dict(codex=codex_connected(), claude=claude_connected(folder), gemini=gemini_connected(folder))


def has_clipflow(servers: object) -> bool:
    """Return whether any of a client's MCP servers is ClipFlow, whatever its name."""
    return isinstance(servers, dict) and any(_is_clipflow(name, server) for name, server in servers.items())


def _is_clipflow(name: str, server: object) -> bool:
    return isinstance(server, dict) and (name == "clipflow" or "clipflow-mcp" in str(server.get("command", "")))


def codex_config() -> Path:
    """Return the Codex configuration of this user."""
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"


def claude_config() -> Path:
    """Return the Claude Code configuration of this user."""
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home()) / ".claude.json"


def codex_connected() -> bool:
    """Return whether Codex has ClipFlow's MCP server."""
    try:
        return has_clipflow(tomllib.loads(codex_config().read_text(encoding="utf8")).get("mcp_servers"))
    except (OSError, ValueError):
        return False


def _client_config(file: Path) -> dict:
    """Read an optional JSON client configuration without exposing its contents."""
    try:
        data = json.loads(file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def claude_connected(folder: Path) -> bool:
    """Return whether Claude Code has ClipFlow's MCP server for this folder, a parent folder or every project."""
    here = folder.resolve()
    places = [here, *here.parents]

    user = _client_config(claude_config())
    projects = user.get("projects")
    names = {os.path.normcase(place) for place in places}
    entries = [user, *(value for key, value in (projects if isinstance(projects, dict) else {}).items()
                       if isinstance(value, dict) and os.path.normcase(Path(key)) in names),
               *(_client_config(place / ".mcp.json") for place in places)]
    return any(has_clipflow(entry.get("mcpServers")) for entry in entries)


def gemini_connected(folder: Path) -> bool:
    """Return whether Antigravity or Gemini CLI has an enabled ClipFlow server for this folder."""
    here = folder.resolve()
    home = Path.home() / ".gemini"
    paths = [home / "config/mcp_config.json", home / "antigravity/mcp_config.json", home / "settings.json"]
    for place in (here, *here.parents):
        paths.extend((place / ".agents/mcp_config.json", place / ".gemini/settings.json"))
    for path in paths:
        servers = _client_config(path).get("mcpServers")
        if not isinstance(servers, dict):
            continue
        for name, server in servers.items():
            if _is_clipflow(name, server) and not server.get("disabled") and any(
                    isinstance(server.get(key), str) and server[key].strip()
                    for key in ("command", "url", "serverUrl", "httpUrl")):
                return True
    return False


def bundled_file(name: str) -> Path:
    """Locate a project resource in an installed wheel.

    Args:
        name: Path of the resource inside `share/clipflow`.

    Raises:
        FileNotFoundError: The installation has no such file.
    """
    from importlib.metadata import distribution

    suffix = ("share", "clipflow", *Path(name).parts)
    for entry in distribution("clipflow").files or ():
        if Path(entry).parts[-len(suffix):] == suffix:
            return Path(entry.locate())
    raise FileNotFoundError(f"Missing ClipFlow resource: {name}.")


def _digest(data: bytes) -> str:
    return sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _project_files(source: Path) -> dict[str, Path]:
    """Map each project path to the file it is copied from."""
    files = {
        path.relative_to(source).as_posix(): path
        for folder in FOLDERS for path in sorted((source / folder).glob("clipflow-*/**/*")) if path.is_file()
    }
    if files:
        files["AGENTS.md"] = INSTRUCTIONS
        files["INDEX.md"] = INDEX
    return files


def install_skills(ws: Workspace, source: Path = SOURCE) -> list[str]:
    """Copy missing skills and update the copies the user has not changed.

    `CLIPFLOW_SKILLS=0` turns this off. An installation without the skill files copies nothing.

    Args:
        ws: Video project that gets the files.
        source: ClipFlow checkout with the skills; an installed wheel is searched instead of the default one.

    Returns:
        The written paths, relative to the project.

    Raises:
        OSError: A file could not be read or written.
        ValueError: A target leads outside the project.
    """
    if os.environ.get("CLIPFLOW_SKILLS") == "0" or ws.root.is_relative_to(source):
        return []  # Folders inside the ClipFlow checkout already see its own skills.
    if source == SOURCE and not (source / "pyproject.toml").is_file():
        try:
            source = bundled_file(PERFORMANCE).parents[len(Path(PERFORMANCE).parts) - 1]
        except FileNotFoundError:
            return []
    updates = {name: path.read_bytes() for name, path in _project_files(source).items()}
    if not updates:
        return []
    for name in ("CLAUDE.md", "GEMINI.md"):
        updates[name] = b"@AGENTS.md\n"
    # Clients often start together. Keep the ownership record and its files in sync.
    path = ws.root / "output/mcp/clipflow"
    ws.direct(path.with_suffix(".skills.lock"))
    try:
        with file_lock(path, "skills", wait_seconds=2):
            return _install_files(ws, ws.contained(ws.root / RECORD), updates)
    except RuntimeError:
        return []  # Another server is installing the same resources.


def _install_files(ws: Workspace, record: Path, updates: dict[str, bytes]) -> list[str]:
    """Write the files the user has not changed, and delete dropped references they never touched.

    Args:
        ws: Video project that gets the files.
        record: File with the hash of every copy ClipFlow wrote.
        updates: New content by path, relative to the project.

    Returns:
        The written paths.
    """
    try:
        known = json.loads(record.read_text(encoding="utf8"))
        known = known if isinstance(known, dict) else {}
    except (FileNotFoundError, ValueError):
        known = {}
    written = []
    placed = dict(known)
    for name, data in updates.items():
        target = ws.contained(ws.root / name)
        digest = _digest(data)
        if target.exists():
            present = _digest(target.read_bytes())
            # A file ClipFlow did not write, or one edited since, belongs to the user.
            if present != known.get(name) or present == digest:
                continue
        elif name in known:
            continue  # The user deleted it.
        target.parent.mkdir(parents=True, exist_ok=True)
        draft = ws.direct(target.with_name(target.name + ".part"))
        draft.write_bytes(data)
        draft.replace(target)
        placed[name] = digest
        written.append(name)
    skills = {Path(name).parent for name in updates if name.endswith("/SKILL.md")}
    active = {Path(name) for name in updates}
    for name in known.keys() - updates.keys():
        path = Path(name)
        if path in active or path.suffix != ".md" or path.parent.name != "references" or path.parent.parent not in skills:
            continue
        try:
            target = ws.direct(ws.root / path)
        except ValueError:
            continue
        if target.is_file() and _digest(target.read_bytes()) == known[name]:
            target.unlink()
            del placed[name]
    if written or placed != known:
        write_json_atomic(record, dict(sorted(placed.items())))
    return written
