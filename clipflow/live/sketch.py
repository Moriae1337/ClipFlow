"""Drawings a viewer attaches to a review note: their stored form, shape and picture for the agent."""

import math
import re

PINK = "#FF4D8D"
_NAMED = dict(pink=PINK, white="#FFFFFF", black="#111111")  # Drawings saved before any colour could be picked.
TOOLS = ("pen", "arrow")
MAX_MARKS, MAX_POINTS = 40, 2000


def check(sketch: dict) -> dict:
    """Return a storable copy of a drawing.

    Points are relative to the picture: 0, 0 is its top left corner and 1, 1 the bottom right one.

    Raises:
        ValueError: The drawing is empty, too large or malformed.
    """
    marks = sketch["marks"]
    if not 1 <= len(marks) <= MAX_MARKS:
        raise ValueError(f"A drawing holds 1 to {MAX_MARKS} strokes.")
    kept = []
    for mark in marks:
        points = [[round(float(x), 4), round(float(y), 4)] for x, y in mark["points"]]
        if mark["tool"] not in TOOLS or not 2 <= len(points) <= MAX_POINTS:
            raise ValueError("Invalid stroke")
        if not all(0 <= value <= 1 for point in points for value in point):
            raise ValueError("A stroke leaves the picture")
        color = ink(mark)
        if not re.fullmatch("#[0-9A-Fa-f]{6}", color):
            raise ValueError("Unknown stroke colour")
        kept.append(dict(tool=mark["tool"], color=color, points=points))
    return dict(frame=int(sketch["frame"]), seconds=float(sketch["seconds"]), marks=kept)


def ink(mark: dict) -> str:
    """Return the stroke's colour as #RRGGBB."""
    color = mark.get("color", PINK)
    return _NAMED.get(color, color)


def inks(mark: dict) -> tuple[str, str]:
    """Return the edge and stroke colours; the edge contrasts, so a stroke shows on a picture of its own colour."""
    color = ink(mark)
    red, green, blue = (int(color[at:at + 2], 16) for at in (1, 3, 5))
    return "#FFFFFF" if 0.299 * red + 0.587 * green + 0.114 * blue < 90 else "#111111", color


def outline(mark: dict, width: float, height: float) -> list[list[tuple[float, float]]]:
    """Return the lines of one stroke in pixels of a `width` x `height` picture."""
    points = [(x * width, y * height) for x, y in mark["points"]]
    if mark["tool"] != "arrow":
        return [points]
    (x0, y0), (x1, y1) = points[0], points[-1]
    angle = math.atan2(y1 - y0, x1 - x0)
    size = min(math.hypot(x1 - x0, y1 - y0) * 0.45, max(width, height) * 0.035)
    wings = [(x1 - size * math.cos(angle + turn), y1 - size * math.sin(angle + turn)) for turn in (0.5, -0.5)]
    return [[(x0, y0), (x1, y1)], [wings[0], (x1, y1), wings[1]]]


def summary(sketch: dict) -> dict:
    """Describe a drawing in numbers: arrows by their ends, pen strokes by the area they cover."""
    marks = []
    for mark in sketch["marks"]:
        points = [[round(value, 3) for value in point] for point in mark["points"]]
        color = ink(mark)
        if mark["tool"] == "arrow":
            marks.append({"tool": "arrow", "color": color, "from": points[0], "to": points[-1]})
        else:
            xs, ys = zip(*points)
            marks.append({"tool": "pen", "color": color, "box": [min(xs), min(ys), max(xs), max(ys)]})
    return dict(frame=sketch["frame"], seconds=sketch["seconds"], marks=marks)


def sheet(pixels, marks: list[dict], edge: int = 900) -> bytes:
    """Return a JPEG with the clean frame first and the same frame with the drawing second.

    Args:
        pixels: The BGR frame the drawing was made on.
        edge: The longest side of each picture; a wide frame is stacked, a tall one goes side by side.
    """
    import cv2
    import numpy as np

    height, width = pixels.shape[:2]
    scale = min(1.0, edge / max(width, height))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    clean = cv2.resize(np.ascontiguousarray(pixels), size, interpolation=cv2.INTER_AREA)
    drawn = clean.copy()
    thick = max(2, round(max(size) / 250))
    for mark in marks:
        lines = [np.round(line).astype(np.int32) for line in outline(mark, *size)]
        for paint, stroke in zip(inks(mark), (thick + 3, thick)):
            shade = tuple(int(paint[at:at + 2], 16) for at in (5, 3, 1))
            cv2.polylines(drawn, lines, False, shade, stroke, cv2.LINE_AA)
    wide = width >= height
    gap = np.full((8, size[0], 3) if wide else (size[1], 8, 3), 255, np.uint8)
    ok, data = cv2.imencode(".jpg", np.concatenate((clean, gap, drawn), axis=0 if wide else 1),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("The drawing could not be encoded.")
    return data.tobytes()
