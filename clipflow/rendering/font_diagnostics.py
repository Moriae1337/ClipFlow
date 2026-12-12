"""Extract per-request font selection evidence from FFmpeg's ASS filter."""

from __future__ import annotations

import re
from collections.abc import Iterable

_REQUEST = r"\((?P<font>[^/\\\r\n]{1,256}), (?P<weight>-?\d{1,10}), (?P<slant>-?\d{1,10})\)"
_SELECT = re.compile(r"fontselect: " + _REQUEST + r" -> .*, \d+, (?P<face>[^/\\\r\n]{1,256})$")
_FALLBACK = re.compile(r"Glyph 0x([0-9a-fA-F]{1,6}) not found, selecting one more font for " + _REQUEST)
_FAILED = re.compile(r"fontselect: failed to find any fallback with glyph 0x([0-9a-fA-F]{1,6}) for font: " + _REQUEST)


def _normalize(name: str) -> str:
    """Ignore punctuation and spacing differences in PostScript names."""
    return "".join(c for c in name.casefold() if c.isalnum())


def font_diagnostics(lines: Iterable[str]) -> dict:
    """Group logged faces and glyph lookups by ASS name, weight and slant.

    Codepoints describe reported lookups only. A single fallback face may
    supply more characters than the one that triggered its selection.
    """
    requests: dict[tuple, dict] = {}
    truncated = False
    for line in lines:
        line = line.strip()
        if line.startswith("[Parsed_ass_"):
            line = line.partition("] ")[2]
        match = _SELECT.fullmatch(line) or _FALLBACK.fullmatch(line) or _FAILED.fullmatch(line)
        if not match:
            continue
        key = match["font"], int(match["weight"]), int(match["slant"])
        if key not in requests:
            if len(requests) >= 64:
                truncated = True
                continue
            requests[key] = {
                "font": key[0], "weight": key[1], "slant": key[2],
                "selected_faces": [], "fallback_codepoints": [], "missing_codepoints": [],
                "warnings": [],
            }
        entry = requests[key]
        if match.re is _SELECT:
            field, value = "selected_faces", match["face"]
        else:
            field = "fallback_codepoints" if match.re is _FALLBACK else "missing_codepoints"
            value = f"U+{int(match[1], 16):04X}"
        if value not in entry[field]:
            if len(entry[field]) < 32:
                entry[field].append(value)
            else:
                truncated = True

    for row in requests.values():
        faces = row["selected_faces"]
        if faces and not _normalize(faces[0]).startswith(_normalize(row["font"])):
            row["warnings"].append("possible_font_substitution")
        if row["fallback_codepoints"]:
            row["warnings"].append("glyph_fallback_requested")
        if row["missing_codepoints"]:
            row["warnings"].append("missing_glyph")
    return {"selections": list(requests.values()), "truncated": truncated}
