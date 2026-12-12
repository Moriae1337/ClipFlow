"""Share the exact same alpha raster between title inspection and export."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from pathlib import Path
from unicodedata import bidirectional, category

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from clipflow.contracts.typography import Title, TypographyPlan


def prepare_title(item: Title, path: Path):
    """Validate the face and build a per-request mask sampler for a single line."""

    @lru_cache(maxsize=4)
    def face(weight):
        font = ImageFont.FreeTypeFont(str(path), item.size)
        if weight is not None:
            try:
                axes = font.get_variation_axes()
            except (OSError, AttributeError) as error:
                raise ValueError(f"{path.name}: no variable weight support") from error
            axis = next((i for i, a in enumerate(axes) if a["name"].lower() in (b"weight", b"wght")), None)
            if axis is None or not axes[axis]["minimum"] <= weight <= axes[axis]["maximum"]:
                raise ValueError(f"{path.name}: unsupported weight {weight}, axes: {axes}")
            values = [a["default"] for a in axes]
            values[axis] = weight
            font.set_variation_by_axes(values)
        return font

    final = face(item.weight)
    if item.from_weight is not None:
        face(item.from_weight)
    missing = bytes(final.getmask("\U0010ffff"))
    suspect = sorted({ch for ch in item.characters if bytes(final.getmask(ch)) == missing})
    info = {"file": path.name, "face": final.getname(), "possible_missing": suspect}
    if item.letter_delay:
        if any(category(c)[0] == "M" or bidirectional(c) in ("AL", "R") for c in item.text):
            raise ValueError("Use whole-line animation for combining marks or right-to-left text")
        # Keep advances fixed at the resting weight so adjacent letters do not jump.
        pen = -sum(final.getlength(c) for c in item.text) / 2
        parts = []
        for char in item.text:
            advance = final.getlength(char)
            if not char.isspace():
                parts.append((char, pen + advance / 2))
            pen += advance
    else:
        parts = [(item.text, 0)]

    @lru_cache(maxsize=1)
    def sample(t):
        draws = []
        samples = item.samples if t < item.entry_frames + item.last_delay else 1
        for i, (text, offset) in enumerate(parts):
            age = t - i * item.letter_delay
            if age < 0:
                continue
            for j in range(samples):
                dt = ((j + 0.5) / samples - 0.5) * item.shutter_degrees / 360
                u = (
                    (age + dt) / item.entry_frames
                    if 0 < age < item.entry_frames
                    else float(age >= item.entry_frames)
                )
                if item.curve == "smoothstep":
                    u = u * u * (3 - 2 * u)
                weight = item.weight
                if item.from_weight is not None:
                    weight = round(item.from_weight + u * (weight - item.from_weight))
                font = face(weight)
                x = round(item.x + offset + (1 - u) * item.from_dx)
                y = round(item.y + (1 - u) * item.from_dy)
                a, b, c, d = font.getbbox(text, anchor="ms")
                draws.append((j, x, y, text, font, (x + a, y + b, x + c, y + d)))
        left, top, right, bottom = zip(*(draw[-1] for draw in draws))
        x0, y0 = min(left), min(top)
        w, h = max(right) - x0, max(bottom) - y0
        if w <= 0 or h <= 0 or w * h > 16_777_216:
            raise ValueError("Empty or oversized title raster")
        total = np.zeros((h, w), dtype=np.uint16)
        for j in range(samples):
            mask = Image.new("L", (w, h))
            pen = ImageDraw.Draw(mask)
            for k, x, y, text, font, _ in draws:
                if k == j:
                    pen.text((x - x0, y - y0), text, font=font, fill=255, anchor="ms")
            total += np.asarray(mask)
        return x0, y0, Image.fromarray(((total + samples // 2) // samples).astype("uint8"))

    return info, sample


def analyze(plan: TypographyPlan, paths: list[Path], size, count, rate, emit=None) -> dict:
    """Report geometric evidence per title and optionally emit straight RGBA frames."""
    width, height = size
    rows, samplers, overlaps = [], [], {}
    warnings = []
    for i, item in enumerate(plan.titles):
        if item.end > count:
            raise ValueError(f"Title {i} extends past frame count {count}")
        info, sampler = prepare_title(item, paths[i])
        samplers.append(sampler)
        hold = max(0, item.end - item.start - item.last_delay - item.entry_frames)
        required = max(plan.min_hold_ms, len(item.characters) * plan.ms_per_character)
        ms = float(1000 * hold / rate)
        rows.append(
            dict(
                index=i,
                font=info,
                hold_frames=hold,
                hold_ms=ms,
                required_ms=required,
                short=ms + 1e-8 < required,
                cropped_frames=0,
                invisible_frames=0,
            )
        )
        if info["possible_missing"]:
            warnings.append(f"Title {i}: check glyph coverage")
        if rows[-1]["short"]:
            warnings.append(f"Title {i}: short settled hold")

    for n in range(count):
        visible = {}
        frame = Image.new("RGBA", size) if emit else None
        for i, item in enumerate(plan.titles):
            if not item.start <= n < item.end:
                continue
            age = min(n - item.start, item.last_delay + item.entry_frames)
            x, y, mask = samplers[i](age)
            box = mask.getbbox()
            if box and (x + box[0] < 0 or y + box[1] < 0 or x + box[2] > width or y + box[3] > height):
                rows[i]["cropped_frames"] += 1
            left, t = max(0, x), max(0, y)
            r, b = min(width, x + mask.width), min(height, y + mask.height)
            view = mask.crop((left - x, t - y, r - x, b - y)) if left < r and t < b else None
            if view is None or not view.getbbox():
                rows[i]["invisible_frames"] += 1
                continue
            visible[i] = (left, t, r, b, view)
            if frame is not None:
                layer = Image.new("RGBA", view.size, item.color)
                layer.putalpha(view)
                frame.alpha_composite(layer, (left, t))
        for i, j in combinations(visible, 2):
            x, y, r, b, a = visible[i]
            u, v, s, d, z = visible[j]
            left, t, right, bottom = max(x, u), max(y, v), min(r, s), min(b, d)
            if left >= right or t >= bottom:
                continue
            first = a.crop((left - x, t - y, right - x, bottom - y))
            second = z.crop((left - u, t - v, right - u, bottom - v))
            if ImageChops.darker(first, second).getextrema()[1] >= 128:
                pair = overlaps.setdefault((i, j), dict(titles=[i, j], first_frame=n, frames=0))
                pair["frames"] += 1
        if emit:
            emit(frame.tobytes())
        for i, item in enumerate(plan.titles):
            if n + 1 == item.end:
                samplers[i].cache_clear()
    for row in rows:
        if row["cropped_frames"] or row["invisible_frames"]:
            warnings.append(f"Title {row['index']}: check visibility")
    if overlaps:
        warnings.append("Inspect intersecting title pairs at alpha >= 128")
    return dict(titles=rows, overlaps=list(overlaps.values()), warnings=warnings)
