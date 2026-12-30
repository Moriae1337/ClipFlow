"""Read dialogue revision files and report speech intervals."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, TypeGuard

from clipflow.core.files import write_json_atomic

VOICES = ".voices.json"
CHECK = ".check.json"
CHAPTER = ".chapter.json"


def cut_artifact(plan: Path, suffix: str) -> Path:
    """Replace only the plan suffix so dotted cut names retain their full identity."""
    return plan.with_name(plan.name.removesuffix(".edit_plan.json") + suffix)


def read(plan: Path, suffix: str) -> dict:
    """Read optional evidence for the exact chapter name."""
    path = cut_artifact(plan, suffix)
    return json.loads(path.read_bytes()) if path.exists() else {}


def save_words(result: dict) -> None:
    """Save the selected plan's word timings and add the path to its report."""
    path = cut_artifact(Path(result["plan"]), ".words.json")
    payload = {k: result[k] for k in ("plan", "transcript_id", "word_time_basis", "voices")}
    write_json_atomic(path, payload, ensure_ascii=False, overwrite=False)
    result["words_path"] = str(path)


def cut_chapter(plan: Path) -> Optional[dict]:
    """Return the plan chapter a saved plan was cut for (`brief`, `story`, `needs`, `clip_needs`, `saws`).

    `None` for a cut made before plans were required.
    """
    path = cut_artifact(plan, CHAPTER)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def is_number(value) -> TypeGuard[float]:
    """Tell whether a value is a finite int or float, not a bool."""
    return type(value) is int or (type(value) is float and math.isfinite(value))


def voice_window(clip: dict, voice: dict) -> tuple[float, float] | None:
    """Return the part of the voice heard over the clip in song seconds."""
    start = max(clip["timeline_start"], voice["at"])
    end = min(clip["timeline_end"], voice["at"] + voice["duration"])
    return (start, end) if start < end else None


def intervals(clips, voices):
    """Report all intersections in song seconds without inferring speaker identity."""
    rows = []
    for i, clip in enumerate(clips):
        for voice in voices:
            window = voice_window(clip, voice)
            if window is None:
                continue
            a, b = window
            row = dict(clip=i, line=voice["line"], start=a, end=b,
                       voice_source_start=voice["source_start"] + (a - voice["at"]))
            if not clip.get("time_map"):
                picture = clip["source_start"] + (a - clip["timeline_start"]) * clip.get("speed", 1)
                row["source_offset_ms"] = round((picture - row["voice_source_start"]) * 1000, 3)
            rows.append(row)
    return rows
