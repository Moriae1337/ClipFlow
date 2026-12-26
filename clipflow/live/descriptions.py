"""Short descriptions of published Live versions: what changed, where and why, in the author's words.

Every version should say why it exists, so the player can replay an edit even when the agent worked
outside the review workflow. `clipflow.live.versions.publish` requires one, and the Codex
Stop hook asks for any that are still missing at the end of a turn.
"""

import json
import time
from pathlib import Path
from typing import Optional

from clipflow.core.files import write_json_atomic
from clipflow.live.activity import revision_key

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


def turn_started(root: Path, run: str) -> None:
    """Remember when a turn began, so its Stop event checks only versions published since.

    Idle lifecycle events never create files: without a Live folder there is nothing to describe.
    """
    if not _live_folders(root):
        return
    turns = _load(root)
    turns[run] = dict(started=time.time(), asked=False)
    kept = sorted(turns.items(), key=lambda item: item[1].get("started", 0))[-TURNS_KEPT:]
    _turns(root).parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(_turns(root), dict(kept))


def _live_folders(root: Path) -> list[Path]:
    """The workspace's Live folder and those of projects inside it, as the Projects tab lists them."""
    folders = [root / "output" / "live", *(root / "output").glob("*/output/live")]
    return [folder for folder in folders if folder.is_dir() and not folder.is_symlink()]


def undescribed(root: Path, since: float) -> list[Path]:
    """Versions published at or after `since` with neither a description nor a journaled step."""
    from clipflow.live.reasons import steps
    from clipflow.live.versions import session_files

    found: list = []
    for folder in _live_folders(root):
        try:
            fresh = [path for path in session_files(folder).values()
                     if path.stat().st_mtime >= since and read(path) is None]
            if fresh:
                journaled = {step["version"] for step in steps(folder) if step["kind"] != "published"}
                found.extend(path for path in fresh if revision_key(path) not in journaled)
        except OSError:
            continue
    return found


def stop_reason(root: Path, run: str) -> dict:
    """Ask once per turn for descriptions still missing; an empty dict lets the agent stop.

    Asking only once keeps a turn from looping when the agent cannot or will not describe a version.
    """
    turns = _load(root)
    turn = turns.get(run)
    if not turn or turn.get("asked"):
        return {}
    missing = undescribed(root, float(turn.get("started", time.time())))
    if not missing:
        return {}
    turn["asked"] = True
    write_json_atomic(_turns(root), turns)
    names = ", ".join(path.relative_to(root).as_posix() for path in missing[:8])
    # Stop reasons become new user prompts: fixed instructions plus derived file names only.
    return {"decision": "block", "reason": (
        f"Before finishing, describe each new Live version for the replay: {names}. "
        f'For each, call review_edit.workflow with op=publish, video=<file> and why="<{HINT}>". Then finish.'
    )}
