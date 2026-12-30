"""Put the ClipFlow skills and editing instructions into a video project."""

import json
import os
from hashlib import sha256
from pathlib import Path

from clipflow.core.file_lock import file_lock
from clipflow.core.files import write_json_atomic
from clipflow.core.workspace import Workspace

SOURCE = Path(__file__).resolve().parents[2]
RECORD = Path(".agents/skills/.clipflow.json")
FOLDERS = (".agents/skills", ".claude/skills")
INSTRUCTIONS = Path(__file__).with_name("project-agents.md")
INDEX = Path(__file__).with_name("INDEX.md")
PERFORMANCE = ".agents/skills/clipflow-performance/SKILL.md"


def bundled_file(name: str) -> Path:
    """Locate a published project resource in the checkout or installed wheel."""
    from importlib.metadata import distribution

    if (SOURCE / "pyproject.toml").is_file():
        return SOURCE / name
    suffix = ("share", "clipflow", *Path(name).parts)
    for entry in distribution("clipflow").files or ():
        if Path(entry).parts[-len(suffix):] == suffix:
            return Path(entry.locate())
    raise FileNotFoundError(f"Missing ClipFlow resource: {name}.")


def _digest(data: bytes) -> str:
    return sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _files(source: Path) -> dict[str, Path]:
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
    updates = {name: path.read_bytes() for name, path in _files(source).items()}
    if not updates:
        return []
    for name in ("CLAUDE.md", "GEMINI.md"):
        updates[name] = b"@AGENTS.md\n"
    # Clients often start together. Keep the ownership record and its files in sync.
    path = ws.root / "output/mcp/clipflow"
    ws.direct(path.with_suffix(".skills.lock"))
    try:
        with file_lock(path, "skills", wait_seconds=2):
            return _install(ws, ws.contained(ws.root / RECORD), updates)
    except RuntimeError:
        return []  # Another server is installing the same resources.


def _install(ws: Workspace, record: Path, updates: dict[str, bytes]) -> list[str]:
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
