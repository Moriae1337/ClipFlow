"""Discover local font names and compare titles with the ASS renderer."""

from __future__ import annotations

import io
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from clipflow.rendering.font_diagnostics import font_diagnostics
from clipflow.rendering.shared_fonts import PREFIX, ass_fonts, shared_directory


def _font_dirs() -> list[Path]:
    """Return standard system and per-user font directories."""
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        return [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts", local / "Microsoft/Windows/Fonts"]
    if sys.platform == "darwin":
        return [Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts"]
    data = os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share"
    home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return [Path.home() / ".fonts", home / "fonts", *(Path(p) / "fonts" for p in data.split(":") if p)]


def installed_font_file(name: str) -> Optional[Path]:
    """Resolve an exact filename under a standard font directory."""
    if Path(name).name != name or Path(name).suffix.lower() not in {".ttf", ".otf"}:
        return None
    for root in _font_dirs():
        for path in root.rglob("*"):
            if path.name == name and path.is_file() and path.resolve().is_relative_to(root.resolve()):
                return path.resolve()
    return None


def _installed_names() -> dict[str, str]:
    """Read family and face names from font metadata, including collections."""
    names = {}
    for root in _font_dirs():
        for path in root.rglob("*"):
            if path.suffix.lower() not in {".ttf", ".otf", ".ttc", ".otc"} or not path.is_file():
                continue
            index = 0
            while True:
                try:
                    family, style = ImageFont.FreeTypeFont(str(path), 16, index=index).getname()
                except OSError:
                    # FreeType signals both unreadable files and the end of a collection this way.
                    break
                candidates = [family]
                if family and style and style != "Regular":
                    candidates.append(f"{family} {style}")
                for name in candidates:
                    if name and "," not in name and name.isprintable():
                        names.setdefault(name.casefold(), name)
                if path.suffix.lower() not in {".ttc", ".otc"}:
                    break
                index += 1
    return names


def _shared_names() -> dict[str, list[str]]:
    folder = shared_directory()
    names = {}
    if folder is not None:
        for path in sorted(folder.iterdir()):
            try:
                family, style = ImageFont.FreeTypeFont(str(path), 16).getname()
            except OSError:
                continue
            for name in [family, f"{family} {style}" if style and style != "Regular" else ""]:
                if name and "," not in name and name.isprintable():
                    names.setdefault(name, []).append(PREFIX + path.name)
    return names


def list_fonts(query: str = "", offset: int = 0, limit: int = 40) -> dict:
    """Page through candidate ASS names matching a case-insensitive substring."""
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Expected a non-negative offset and a limit from 1 to 100")
    needle = query.strip().casefold()
    catalog = _installed_names()
    shared = _shared_names()
    catalog.update({name.casefold(): name for name in shared})
    names = sorted((name for key, name in catalog.items() if needle in key), key=str.casefold)
    end = offset + limit
    page = names[offset:end]
    result = {"fonts": page, "total": len(names), "next_offset": end if end < len(names) else None}
    files = {name: shared[name] for name in page if name in shared}
    if files:
        result["shared_files"] = files
    return result


def _selection(log: str) -> dict:
    """Report selected faces and glyph fallbacks separately from the requested name."""
    selections = font_diagnostics(log.splitlines())["selections"]
    faces = [face for row in selections for face in row["selected_faces"]]
    return {
        "selected_faces": list(dict.fromkeys(faces)),
        "glyph_fallback_reported": any(row["fallback_codepoints"] for row in selections),
    }


def _render_title(
    work: Path, name: str, text: str, *, width: int, height: int, font_size: float,
    spacing: float = 0, outline: float = 0,
) -> tuple[Image.Image, tuple[int, int, int, int], str]:
    """Render a centered mask with white fill and outline so both contribute to the bounds."""
    # libass clamps negative style spacing to zero but honors signed inline spacing.
    spacing_tag = rf"{{\fsp{spacing}}}" if spacing else ""
    script = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,{name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,&H00000000,0,0,0,0,100,100,0,0,1,{outline},0,5,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:01.00,Title,,0,0,0,,{spacing_tag}{text}
"""
    (work / "sample.ass").write_text(script, encoding="utf-8")
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-f", "lavfi", "-i",
            f"color=black:s={width}x{height}:r=1:d=1", "-vf", "ass=sample.ass" + ass_fonts(),
            "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1",
        ],
        cwd=work, capture_output=True, timeout=15,
    )
    log = result.stderr.decode("utf-8", errors="replace")
    if result.returncode or len(result.stdout) != width * height:
        raise RuntimeError(f"Font preview failed for {name}: {log[-500:]}")
    sample = Image.frombytes("L", (width, height), result.stdout)
    bounds = sample.getbbox()
    if not bounds or 0 in bounds[:2] or bounds[2] == width or bounds[3] == height:
        raise ValueError(f"Empty or clipped sample for {name}. Try a shorter visible title.")
    return sample.crop(bounds), bounds, log


def _sample(work: Path, name: str, text: str) -> tuple[Image.Image, dict]:
    """Render one title in isolation so font selection messages belong to one request."""
    sample, _, log = _render_title(work, name, text, width=8192, height=160, font_size=76)
    return sample, {"font": name, **_selection(log)}


def _sheet(rows: list[tuple[Image.Image, dict]]) -> bytes:
    """Fit all samples at a shared scale to preserve relative type sizes."""
    width, height = 1200, 136
    sheet = Image.new("RGB", (width, height * len(rows)), "#10151e")
    draw = ImageDraw.Draw(sheet)
    try:
        label = ImageFont.load_default(size=18)
    except TypeError:  # Pillow 10.0 has a fixed-size default font.
        label = ImageFont.load_default()
    scale = min(1, (width - 64) / max(im.width for im, _ in rows), 84 / max(im.height for im, _ in rows))
    for i, (sample, info) in enumerate(rows):
        y = i * height
        draw.line((0, y, width, y), fill="#344052")
        draw.text((28, y + 12), f"{i + 1:02}    {info['font']}", font=label, fill="#87d9f6")
        selected = " + ".join(info["selected_faces"]) or "Face unavailable"
        if info["glyph_fallback_reported"]:
            selected = "Glyph fallback    /    " + selected
        color = "#ffbd78" if info["glyph_fallback_reported"] else "#aab9cf"
        draw.text((width - 28, y + 12), selected, font=label, fill=color, anchor="ra")
        if scale < 1:
            sample = sample.resize(
                (max(1, round(sample.width * scale)), max(1, round(sample.height * scale))),
                Image.Resampling.LANCZOS,
            )
        x, top = (width - sample.width) // 2, y + 81 - sample.height // 2
        sheet.paste("#f5f7fc", (x, top, x + sample.width, top + sample.height), sample)
    buffer = io.BytesIO()
    sheet.save(buffer, "JPEG", quality=94)
    return buffer.getvalue()


def _title_fonts(text: str, fonts: list[str]) -> list[str]:
    """Validate literal single-line text and resolve installed ASS candidates."""
    if not text.strip() or len(text) > 64 or not text.isprintable() or any(c in text for c in "{}\\"):
        raise ValueError("Expected 1 to 64 printable characters without ASS braces or backslashes")
    catalog = _installed_names()
    catalog.update({name.casefold(): name for name in _shared_names()})
    names = []
    for font in fonts:
        name = catalog.get(font.strip().casefold())
        if not name:
            raise ValueError(f"Unknown font {font!r}. Choose a name from list_fonts.")
        names.append(name)
    return names


def preview_fonts(text: str, fonts: list[str]) -> dict:
    """Compare one plain title across installed names in input order."""
    if not 1 <= len(fonts) <= 8:
        raise ValueError("Expected 1 to 8 fonts")
    names = _title_fonts(text, fonts)
    with tempfile.TemporaryDirectory() as directory:
        rows = [_sample(Path(directory), name, text) for name in names]
    return {"text": text, "samples": [info for _, info in rows], "sheets": [_sheet(rows)]}


def measure_text(text: str, font: str, font_size: float, spacing: float = 0, outline: float = 0) -> dict:
    """Measure visible ASS pixels including the outline at 1:1 script resolution.

    :returns: Bounds relative to the alignment 5 anchor, with exclusive right and bottom edges.
    """
    if not 1 <= font_size <= 512 or not -128 <= spacing <= 128 or not 0 <= outline <= 64:
        raise ValueError("Expected font_size 1–512, spacing -128–128 and outline 0–64")
    name = _title_fonts(text, [font])[0]
    # Leave room for wide glyphs and bearings. Reject oversized masks before allocating them.
    width = 2 * math.ceil((len(text) + 2) * (font_size + abs(spacing) / 2) + outline + 16)
    height = 2 * math.ceil(1.5 * font_size + outline + 16)
    if width > 32768 or width * height > 32 * 1024 * 1024:
        raise ValueError("Measurement canvas too large. Shorten the text or reduce the font size or spacing.")
    with tempfile.TemporaryDirectory() as directory:
        mask, bounds, log = _render_title(
            Path(directory), name, text, width=width, height=height,
            font_size=font_size, spacing=spacing, outline=outline,
        )
    left, top, right, bottom = bounds
    return {
        "width": mask.width,
        "height": mask.height,
        "alignment": 5,
        "bounds": {
            "left": left - width // 2,
            "top": top - height // 2,
            "right": right - width // 2,
            "bottom": bottom - height // 2,
        },
        "font_diagnostics": font_diagnostics(log.splitlines()),
    }
