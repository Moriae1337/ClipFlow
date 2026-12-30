"""List the videos and songs available to one edit."""

from functools import cache, partial
from pathlib import Path
from typing import Callable, Optional

from clipflow.core.workspace import VIDEO_SUFFIXES, Workspace
from clipflow.live.edits.versions import session_files
from clipflow.live.review import journal
from clipflow.live.review.version_changes import project_for, read_plan

USED, UNUSED, MUSIC = "In this version", "Not in it", "Music"


def clock(seconds: float) -> str:
    """Minutes, seconds and tenths, as in `02:21.4`."""
    tenths = round(seconds * 10)
    return f"{tenths // 600:02d}:{tenths // 10 % 60:02d}.{tenths % 10}"


def _resolve(roots: list[Path], name: str) -> Optional[Path]:
    """Find a plan's file by its workspace path or its `shared:`/`project:` reference."""
    for root in roots:
        try:
            workspace = Workspace(root)
            if ":" in name[2:]:
                video = Path(name).suffix.lower() in VIDEO_SUFFIXES
                return workspace.visual_asset(name) if video else workspace.sound_effect(name)
            path = (root / name).resolve()
            if path.is_file():
                return path
        except (OSError, ValueError):
            continue
    return None


def _reference(base: Path, path: Path) -> str:
    """Name a file the way the agent's tools take it: from the workspace when it lies there."""
    return path.relative_to(base).as_posix() if path.is_relative_to(base) else str(path)


def _planned(resolve: Callable[[str], Optional[Path]], plan: dict) -> tuple[list[Optional[Path]], list[str]]:
    """Read the clips of one plan in timeline order, each with its video, and the songs it plays."""
    edit, tracks = plan.get("edit") or {}, (plan.get("audio") or {}).get("tracks") or []
    clips = [resolve(clip["asset_path"])
             for clip in sorted(edit.get("clips") or [], key=lambda c: c["timeline_start"])]
    songs = [event["path"] for track in tracks if track.get("role") == "music" for event in track["events"]]
    if not tracks and edit.get("music_path"):
        songs.append(edit["music_path"])
    return clips, songs


def footage(base: Path, folder: Path, session: Optional[str], version: Optional[Path] = None, *,
            revision: Optional[str] = None) -> list[dict]:
    """List the songs and videos used across versions of this edit.

    Videos of `version` come first, then those of its other versions and those the agent only opened.

    Args:
        folder: The Live folder; plan paths start two folders above it, or at the workspace `base`.

    Returns:
        Rows with `path`, `start` and `end` in source seconds (an `end` of None is the whole file).
    """
    roots = list(dict.fromkeys((folder.parent.parent, base)))
    resolve = cache(partial(_resolve, roots))
    versions = session_files(folder, session) if folder.is_dir() else {}
    version = version or versions.get(revision or "")
    others = reversed(versions.values())
    plans = [read_plan(path) or {} for path in dict.fromkeys([*([version] if version else []), *others])]
    used: set[Path] = set()
    videos, songs = [], []
    for index, plan in enumerate(plans):
        clips, music = _planned(resolve, plan)
        videos += clips
        songs += music
        if version and index == 0:
            used.update(filter(None, clips))
    # A clip ClipFlow rendered itself leads on to the videos it was made from.
    for video in dict.fromkeys(filter(None, videos)):
        videos += [resolve(clip["asset_path"])
                   for clip in ((project_for(video) or {}).get("edit") or {}).get("clips") or []]
    for name in journal.files(folder, session):
        suffix = Path(name).suffix.lower()
        if suffix in VIDEO_SUFFIXES:
            videos.append(resolve(name))
        elif suffix != ".wav":  # Those are the agent's own mixes and effects.
            songs.append(name)
    rows: list[dict] = [dict(key=str(song), kind="music", path=str(song), group=MUSIC, title=song.stem, meta=song.name, used=False,
                 source="footage") for song in dict.fromkeys(filter(None, map(resolve, songs)))]
    for video in dict.fromkeys(filter(None, videos)):
        rows.append(dict(key=f"{video}#0.000", kind="shot", path=str(video), start=0.0, end=None,
                         used=video in used, group=USED if video in used else UNUSED,
                         title=video.stem, meta=video.name, source="footage"))
    root = base.resolve()
    return [dict(row, reference=_reference(root, Path(row["path"]))) for row in rows]
