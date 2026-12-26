"""List what one edit can draw on: every shot of the videos it works with, and its songs."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Optional

from clipflow.core.paths import configured_catalog, previous_catalog
from clipflow.core.workspace import Workspace
from clipflow.live import journal
from clipflow.live.version_changes import project_for, read_plan
from clipflow.live.versions import session_files

VIDEO = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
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
                video = Path(name).suffix.lower() in VIDEO
                return workspace.visual_asset(name) if video else workspace.sound_effect(name)
            path = (root / name).resolve()
            if path.is_file():
                return path
        except (OSError, ValueError):
            continue
    return None


def _analyzed(base: Path, video: Path) -> list[tuple[float, float, str]]:
    """Read the saved shots of a video as start, end and the words spoken in it, without changing any database."""
    catalogs = [base / ".clipflow-library/catalog.sqlite3"]
    try:
        catalogs[:0] = [c for c in (configured_catalog(), previous_catalog(base.resolve())) if c]
    except (OSError, ValueError):
        pass
    for catalog in catalogs:
        if not catalog.is_file():
            continue
        try:
            with closing(sqlite3.connect(f"{catalog.resolve().as_uri()}?mode=ro", uri=True, timeout=1)) as db:
                source = next((key for key, path in db.execute("SELECT source_id, path FROM sources")
                               if os.path.normcase(path) == os.path.normcase(str(video))), None)
                analysis = source and db.execute(
                    "SELECT analysis_id FROM analyses WHERE source_id = ? ORDER BY rowid DESC LIMIT 1", (source,)).fetchone()
                if not analysis:
                    continue
                shots = db.execute("SELECT source_start, source_end FROM shots WHERE analysis_id = ? ORDER BY source_start",
                                   analysis).fetchall()
                lines = db.execute(
                    "SELECT start, end, text FROM speech_segments WHERE transcript_id = (SELECT transcript_id FROM "
                    "transcripts WHERE source_id = ? ORDER BY rowid DESC LIMIT 1) ORDER BY start", (source,)).fetchall()
        except sqlite3.Error:
            continue
        if shots:
            return [(start, end, " ".join(text.strip() for first, last, text in lines if first < end and last > start))
                    for start, end in shots]
    return []


def _reference(base: Path, path: Path) -> str:
    """Name a file the way the agent's tools take it: from the workspace when it lies there."""
    return path.relative_to(base).as_posix() if path.is_relative_to(base) else str(path)


def _shot(video: Path, start: float, end: Optional[float], used: bool, title: str, words: str = "") -> dict:
    return dict(key=f"{video}#{start:.3f}", kind="shot", path=str(video), start=start, end=end, used=used,
                group=USED if used else UNUSED, title=title, meta=words or video.name, source="footage")


def _planned(roots: list[Path], plan: dict) -> tuple[list[tuple[Optional[Path], dict]], list[str]]:
    """Read the clips of one plan in timeline order, each with its video, and the songs it plays."""
    edit, tracks = plan.get("edit") or {}, (plan.get("audio") or {}).get("tracks") or []
    clips = [(_resolve(roots, clip["asset_path"]), clip)
             for clip in sorted(edit.get("clips") or [], key=lambda c: c["timeline_start"])]
    songs = [event["path"] for track in tracks if track.get("role") == "music" for event in track["events"]]
    if not tracks and edit.get("music_path"):
        songs.append(edit["music_path"])
    return clips, songs


def footage(base: Path, folder: Path, session: Optional[str], version: Optional[Path]) -> list[dict]:
    """List the songs and every shot of every video this edit works with, also in its other versions.

    Videos of `version` come first, then those of its other versions and those the agent only opened.

    Args:
        folder: The Live folder; plan paths start two folders above it, or at the workspace `base`.

    Returns:
        Rows with `path`, `start` and `end` in source seconds (an `end` of None is the whole file).
    """
    roots = list(dict.fromkeys((folder.parent.parent, base)))
    others = reversed(session_files(folder, session).values()) if folder.is_dir() else ()
    plans = [read_plan(path) or {} for path in dict.fromkeys([*([version] if version else []), *others])]
    used: dict[Path, list[tuple[float, float]]] = {}
    videos, songs = [], []
    for index, plan in enumerate(plans):
        clips, music = _planned(roots, plan)
        videos += [video for video, _ in clips]
        songs += music
        if version and index == 0:
            for video, clip in clips:
                if video:
                    used.setdefault(video, []).append((clip["source_start"], clip["source_end"]))
    # A clip ClipFlow rendered itself leads on to the videos it was made from.
    for video in dict.fromkeys(filter(None, videos)):
        videos += [_resolve(roots, clip["asset_path"])
                   for clip in ((project_for(video) or {}).get("edit") or {}).get("clips") or []]
    for name in journal.files(folder, session):
        suffix = Path(name).suffix.lower()
        if suffix in VIDEO:
            videos.append(_resolve(roots, name))
        elif suffix != ".wav":  # Those are the agent's own mixes and effects.
            songs.append(name)
    rows: list[dict] = [dict(key=str(song), kind="music", path=str(song), group=MUSIC, title=song.stem, meta=song.name, used=False,
                 source="footage") for song in dict.fromkeys(filter(None, (_resolve(roots, name) for name in songs)))]
    for video in dict.fromkeys(filter(None, videos)):
        spans = used.get(video, [])
        shots = [_shot(video, start, end, any(first < end - 0.05 and last > start + 0.05 for first, last in spans),
                       f"{clock(start)}  {video.stem}", words) for start, end, words in _analyzed(base, video)]
        rows += shots or [_shot(video, 0.0, None, bool(spans), video.stem)]
    return [dict(row, reference=_reference(base.resolve(), Path(row["path"]))) for row in rows]
