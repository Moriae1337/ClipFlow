"""Put the ClipFlow skills and editing instructions into a video project."""

import json
import os
from hashlib import sha256
from pathlib import Path

from clipflow.core.workspace import Workspace

SOURCE = Path(__file__).resolve().parents[2]
RECORD = Path(".agents/skills/.clipflow.json")
FOLDERS = (".agents/skills", ".claude/skills")
INSTRUCTIONS = "templates/editor/AGENTS.md"
PERFORMANCE = ".agents/skills/clipflow-performance/SKILL.md"
_OLD_PERFORMANCE = ".agents/skills/clipflow-picture/references/performance.md"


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
    if files and (source / INSTRUCTIONS).is_file():
        files["AGENTS.md"] = source / INSTRUCTIONS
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
    if os.environ.get("CLIPFLOW_SKILLS") == "0" or ws.root == source or ws.root.is_relative_to(source):
        return []  # Folders inside the ClipFlow checkout already see its own skills.
    if source == SOURCE and not (source / "pyproject.toml").is_file():
        try:
            source = bundled_file(INSTRUCTIONS).parents[2]
        except FileNotFoundError:
            return []
    record = ws.contained(ws.root / RECORD)
    try:
        known = json.loads(record.read_text(encoding="utf8"))
        known = known if isinstance(known, dict) else {}
    except (FileNotFoundError, ValueError):
        known = {}
    written = []
    placed = dict(known)
    files = _files(source)
    updates = {name: path.read_bytes() for name, path in files.items()}
    # Preserve links in locally edited skills without maintaining a second guide.
    if PERFORMANCE in files and _OLD_PERFORMANCE in known:
        updates[_OLD_PERFORMANCE] = b"Read [clipflow-performance](../../clipflow-performance/SKILL.md).\n"
    for name, data in updates.items():
        target = ws.contained(ws.root / name)
        if target.exists():
            present = _digest(target.read_bytes())
            # A file ClipFlow did not write, or one edited since, belongs to the user.
            if present != known.get(name) or present == _digest(data):
                continue
        elif name in known:
            continue  # The user deleted it.
        target.parent.mkdir(parents=True, exist_ok=True)
        draft = target.with_name(target.name + ".part")
        draft.write_bytes(data)
        draft.replace(target)
        placed[name] = _digest(data)
        written.append(name)
    if written:
        record.write_text(json.dumps(placed, indent=2, sort_keys=True) + "\n", encoding="utf8")
    return written
