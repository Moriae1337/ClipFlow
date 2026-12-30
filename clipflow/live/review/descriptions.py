"""Short descriptions of published Live versions: what changed, where and why, in the author's words.

Every version should say why it exists, so the player can replay an edit even when the agent worked
outside ClipFlow. `clipflow.live.edits.versions.publish` requires one, and the client's
Stop hook asks for any that are still missing at the end of a turn.
"""

import json
import os
import time
from pathlib import Path
from typing import Optional

from clipflow.core.file_lock import file_lock
from clipflow.core.files import write_json_atomic
from clipflow.live.edits.identity import revision_key

MIN_CHARS, MAX_CHARS = 15, 600
HINT = 'what changed, where (seconds) and why, e.g. "Warmer grade on faces at 2.0-4.5s so the eyes read."'
TURNS_KEPT = 50


def check(why: Optional[str]) -> str:
    """Return a usable description or raise with what a good one contains."""
    text = " ".join((why or "").split())
    if len(text) < MIN_CHARS or len(text.split()) < 3:
        raise ValueError(f"Describe this version for the Live replay: {HINT}")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Keep the description under {MAX_CHARS} characters.")
    return text


def _file(snapshot: Path) -> Path:
    return snapshot.parent / f".why-{revision_key(snapshot)}.json"


def describe(snapshot: Path, why: str) -> None:
    """Store or replace the description of one published version."""
    if not snapshot.is_file() or snapshot.parent.name != "live":
        raise ValueError("Choose a version inside an output/live folder.")
    write_json_atomic(_file(snapshot), dict(why=check(why), updated=time.time()))


def read(snapshot: Path) -> Optional[str]:
    """Return the saved reason of one version, or `None` when there is none."""
    try:
        data = json.loads(_file(snapshot).read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    return data.get("why") if isinstance(data, dict) and isinstance(data.get("why"), str) else None


# Turn tracking for the Stop hook

def _turns(root: Path) -> Path:
    return root / "output" / "mcp" / "live-turns.json"


def _load(root: Path) -> dict:
    try:
        data = json.loads(_turns(root).read_text(encoding="utf8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def turn_started(root: Path, run: str, *, track_components=False) -> None:
    """Remember when a turn began, so its Stop event checks only versions published since.

    Command hooks also need the start time for Library checks across processes.
    """
    if not track_components and not _live_folders(root):
        return
    with file_lock(_turns(root), "turns", wait_seconds=1):
        turns = _load(root)
        turns[run] = dict(started=time.time(), asked=False)
        kept = sorted(turns.items(), key=lambda item: item[1].get("started", 0))[-TURNS_KEPT:]
        write_json_atomic(_turns(root), dict(kept))


def _live_folders(root: Path) -> list[Path]:
    """The workspace's Live folder and those of projects inside it, as the Projects tab lists them."""
    folders = [root / "output" / "live", *(root / "output").glob("*/output/live")]
    return [folder for folder in folders if folder.is_dir() and not folder.is_symlink()]


def undescribed(root: Path, since: float) -> list[Path]:
    """Return undescribed versions since the turn began, allowing one Windows tick."""
    from clipflow.live.edits.versions import session_files

    # A new file's Windows timestamp can lag the wall clock by one tick.
    cutoff = since - 0.016 if os.name == "nt" else since
    found: list = []
    for folder in _live_folders(root):
        try:
            found.extend(path for path in session_files(folder).values()
                         if path.stat().st_mtime >= cutoff and read(path) is None)
        except OSError:
            continue
    return found


def finish_turn(root: Path, run: str) -> Optional[float]:
    """Claim the turn once for end-of-turn reminders and return its start in seconds."""
    if not _turns(root).is_file():
        return None
    with file_lock(_turns(root), "turns", wait_seconds=1):
        turns = _load(root)
        turn = turns.pop(run, None)
        if not turn or turn.get("asked"):
            return None
        write_json_atomic(_turns(root), turns)
        return float(turn["started"])


def stop_reason(root: Path, since: Optional[float]) -> dict:
    """Ask for descriptions still missing from this turn."""
    missing = undescribed(root, since) if since is not None else []
    if not missing:
        return {}
    names = ", ".join(path.relative_to(root).as_posix() for path in missing[:8])
    # Stop reasons become new user prompts: fixed instructions plus derived file names only.
    return {"decision": "block", "reason": (
        f"Before finishing, describe each new Live version for the replay: {names}. "
        f'For each, call review_edit.workflow with op=publish, video=<file> and why="<{HINT}>". Then finish.'
    )}
