"""The size and frame rate the user picks for an edit, under the picture or in Settings.

Both change one record in the edit's session, which holds from the next version on.
"""

import re
from pathlib import Path
from typing import Any, Optional

from clipflow.core.files import write_json_atomic
from clipflow.live.edits import projects as live_projects
from clipflow.live.edits.versions import current_session, session_files
from clipflow.live.review import feedback as live_feedback
from clipflow.setup.settings import FULL_HD, RESOLUTIONS, resolution_box

Size = tuple[int, int]
_SHAPES = ((FULL_HD, "wide"), (FULL_HD[::-1], "vertical"), ((FULL_HD[1], FULL_HD[1]), "square"))
_MIN_SIDE, _MAX_SIDE = 16, 7680
_MAX_FPS = 120
RATES = (24, 25, 30, 48, 60)
_ROW = dict(kind="choice", health="ready", state="ready", environment="",
            note="For this edit, from the next version on. Also under the picture.")
REFRAME = ("Reframe every shot so the main subject stays large and visible, move titles and overlays into the new "
           "frame, set the project's width and height, check a frame of every shot, then render.")


def text(size: Size) -> str:
    return f"{size[0]}\u00d7{size[1]}"


def same_shape(one: Size, other: Size) -> bool:
    """Whether a picture fills both sizes without visible bars or cropping."""
    return abs(one[0] * other[1] / (one[1] * other[0]) - 1) < 0.01


def fit(size: Size, box: Size, enlarge: bool = True) -> Size:
    """Scale a size into a box, turned to match it, with the even sides encoders need."""
    scale = min(max(box) / max(size), min(box) / min(size))
    if not enlarge:
        scale = min(scale, 1)
    return max(2, round(size[0] * scale / 2) * 2), max(2, round(size[1] * scale / 2) * 2)


def offers(size: Size) -> list[list[tuple[Size, str]]]:
    """Sizes to pick from with their names: first the same shape, then the others."""
    same = [(fit(size, resolution_box(h)), name) for h, name in RESOLUTIONS.items()]
    return [same, [(shape, name) for shape, name in _SHAPES if not same_shape(size, shape)]]


def check(size) -> Size:
    """Return a usable (width, height) or raise ValueError."""
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(side) is not int or side % 2 or not _MIN_SIDE <= side <= _MAX_SIDE for side in size)):
        raise ValueError(f"Give the size as two even numbers, [width, height], each from {_MIN_SIDE} to {_MAX_SIDE}.")
    return size[0], size[1]


def parse(typed: str) -> Size:
    """Read a typed size such as `1280x536`, or raise ValueError with a user-facing reason."""
    sides = re.fullmatch(r"\s*([0-9]{1,5})\s*[xX*\u00d7\u0445\u0425 ]\s*([0-9]{1,5})\s*", typed)
    if not sides:
        raise ValueError("Type width and height, such as 1920x1080.")
    width, height = map(int, sides.groups())
    if not (_MIN_SIDE <= width <= _MAX_SIDE and _MIN_SIDE <= height <= _MAX_SIDE):
        raise ValueError(f"Each side must be from {_MIN_SIDE} to {_MAX_SIDE} pixels.")
    if width % 2 or height % 2:
        raise ValueError(f"Both sides must be even, such as {width + width % 2}x{height + height % 2}.")
    return width, height


def check_rate(rate) -> int:
    if type(rate) is not int or not 1 <= rate <= _MAX_FPS:
        raise ValueError(f"Give the frame rate as a whole number from 1 to {_MAX_FPS}.")
    return rate


def parse_rate(typed: str) -> int:
    """Read a typed frame rate, or raise ValueError with a user-facing reason."""
    if not re.fullmatch(r"\s*[0-9]{1,3}\s*", typed):
        raise ValueError(f"Type a whole number from 1 to {_MAX_FPS}.")
    return check_rate(int(typed))


def chosen(folder: Path, session: Optional[str] = None) -> Optional[Size]:
    """The size picked for one session (None: the agent's current one)."""
    row = live_projects.details(folder, session)
    try:
        return check(row.get("size"))
    except ValueError:
        return None


def chosen_rate(folder: Path, session: Optional[str] = None) -> Optional[int]:
    """The frame rate picked for one session (None: the agent's current one)."""
    rate = live_projects.details(folder, session).get("fps")
    try:
        return check_rate(rate)
    except ValueError:
        return None


def rate_setting(rate: Optional[int], now: Optional[int]) -> dict:
    """Describe the frame rate as a row of the Settings panel; see `setting`."""
    first = "Same as the last version" if now else "Same as the footage"
    used = str(rate or now or first)
    if rate and now and rate != now:
        used = f"{now} \u2192 {rate}"
    return dict(_ROW, key="fps", label="Frames per second", used=used, chosen=str(rate or ""),
                purpose="Effects and markers keep their moments. A higher rate won't smooth out the footage itself.",
                options=[("", first), *((str(value), str(value)) for value in RATES)],
                hint=f"Pick one or type a whole number from 1 to {_MAX_FPS}.")


def setting(size: Optional[Size], now: Optional[Size]) -> dict:
    """Describe the size as a row of the Settings panel.

    Args:
        size: The picked size, or None.
        now: Size of the newest version, or None before the first one.
    """
    options = [("", "Same as the last version" if now else "Same as the footage")]
    options += [(text(other), f"{text(other)}  {name}") for group in offers(now or FULL_HD) for other, name in group]
    shown = size or now
    used = text(shown) if shown else options[0][1]
    if size and now and size != now:
        used = f"{text(now)} \u2192 {used}"
    return dict(_ROW, key="size", label="Video size", used=used, options=options, chosen=text(size) if size else "",
                purpose="Bigger renders slower and won't make the footage sharper.",
                hint="Pick one or type a size, such as 1280x536.")


def choose(folder: Path, size: Size, now: Size, session: Optional[str] = None, info: Optional[dict] = None) -> bool:
    """Record the user's size. Another shape also leaves the agent a note, because every shot needs new framing.

    Args:
        now: Size of the newest version.
        info: Navigation of the newest version, which anchors the note.

    Returns:
        Whether the agent has to reframe the edit.
    """
    size, session = check(size), session or current_session(folder)
    _withdraw(folder, session)
    reframe, key = not same_shape(size, now), None
    if reframe:
        key = live_feedback.add(folder, next(reversed(session_files(folder, session))),
                                f"Change the format to {text(size)}. The old framing does not fit. {REFRAME}",
                                0, 0, 0.0, 0.0, info or {}, session=session)
    live_projects.change(folder, session, size=list(size), size_note=key)
    return reframe


def record(folder: Path, size: Optional[Size] = None, rate: Optional[int] = None) -> None:
    """Keep what the user named to the agent, or picked before the first version. None leaves a field as it is."""
    if folder.is_dir():
        session = current_session(folder)
        picked: dict[str, Any] = dict(fps=rate) if rate else {}
        if size:
            _withdraw(folder, session)
            picked.update(size=list(size), size_note=None)
        _store(folder, session, picked)


def choose_rate(folder: Path, rate: Optional[int], session: Optional[str] = None) -> None:
    """Record the user's frame rate; None lets the project's own rate hold again."""
    _store(folder, session or current_session(folder), dict(fps=rate))


def clear(folder: Path, session: Optional[str] = None) -> None:
    """Drop the picked size, so the project's own size holds again."""
    session = session or current_session(folder)
    _withdraw(folder, session)
    _store(folder, session, dict(size=None, size_note=None))


def _store(folder: Path, session: str, picked: dict) -> None:
    if session_files(folder, session):
        live_projects.change(folder, session, **picked)
    else:
        write_json_atomic(folder / ".session.json", {"previous": [], **live_projects.details(folder), **picked})


def _withdraw(folder: Path, session: str) -> None:
    """Resolve the note of an earlier pick, which no longer holds."""
    former = live_projects.details(folder, session).get("size_note")
    for note in live_feedback.notes(folder, include_resolved=False, session=session):
        if note["id"] == former:
            live_feedback.update(folder, former, note["version"], "resolved", user=True, session=session)
