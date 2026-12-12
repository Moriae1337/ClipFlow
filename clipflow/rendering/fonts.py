"""Discover local font names and compare titles with the ASS renderer."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from clipflow.rendering.font_diagnostics import font_diagnostics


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


def list_fonts(query: str = "", offset: int = 0, limit: int = 40) -> dict:
    """Page through candidate ASS names matching a case-insensitive substring."""
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Expected a non-negative offset and a limit from 1 to 100")
    needle = query.strip().casefold()
    names = sorted((name for key, name in _installed_names().items() if needle in key), key=str.casefold)
    end = offset + limit
    return {"fonts": names[offset:end], "total": len(names), "next_offset": end if end < len(names) else None}


def _selection(log: str) -> dict:
    """Report selected faces and glyph fallbacks separately from the requested name."""
    selections = font_diagnostics(log.splitlines())["selections"]
    faces = [face for row in selections for face in row["selected_faces"]]
    return {
        "selected_faces": list(dict.fromkeys(faces)),
        "glyph_fallback_reported": any(row["fallback_codepoints"] for row in selections),
    }


def _sample(work: Path, name: str, text: str) -> tuple[Image.Image, dict]:
    """Render one title in isolation so font selection messages belong to one request."""
    width, height = 8192, 160
    script = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,{name},76,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:01.00,Title,,0,0,0,,{text}
"""
    (work / "sample.ass").write_text(script, encoding="utf-8")
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-f", "lavfi", "-i",
            f"color=black:s={width}x{height}:r=1:d=1", "-vf", "ass=sample.ass",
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
    return sample.crop(bounds), {"font": name, **_selection(log)}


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


def preview_fonts(text: str, fonts: list[str]) -> dict:
    """Compare one plain title across installed names in input order."""
    if not 1 <= len(fonts) <= 8:
        raise ValueError("Expected 1 to 8 fonts")
    if not text.strip() or len(text) > 64 or not text.isprintable() or any(c in text for c in "{}\\"):
        raise ValueError("Expected 1 to 64 printable characters without ASS braces or backslashes")
    catalog = _installed_names()
    names = []
    for font in fonts:
        name = catalog.get(font.strip().casefold())
        if not name:
            raise ValueError(f"Unknown font {font!r}. Choose a name from list_fonts.")
        names.append(name)
    with tempfile.TemporaryDirectory() as directory:
        rows = [_sample(Path(directory), name, text) for name in names]
    return {"text": text, "samples": [info for _, info in rows], "sheets": [_sheet(rows)]}
