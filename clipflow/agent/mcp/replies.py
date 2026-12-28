"""Shape what a tool returns: compact JSON, labelled pictures and tool names the agent knows."""

import base64
import json
import re

from pydantic_core import to_json

_LEADING = ("error", "state", "output", "video", "preview", "plan", "path", "master", "audio_lock", "lufs",
            "peak_dbtp", "warnings", "review_workflow")


def compact_blocks(result):
    """Remove FastMCP indentation without changing structured data, media or numeric literals."""
    parts = result[0] if isinstance(result, tuple) else result
    if not isinstance(parts, list):
        return result
    updated = None
    for index, part in enumerate(parts):
        if getattr(part, "type", None) != "text" or not part.text.startswith(("{\n", "[\n")):
            continue
        try:
            json.loads(part.text)
        except (ValueError, RecursionError):
            continue
        # Only LF is a formatting break. Other Unicode line separators may occur inside strings.
        text = "".join(line.strip() for line in part.text.split("\n"))
        if updated is None:
            updated = parts.copy()
        updated[index] = part.model_copy(update={"text": text})
    if updated is None:
        return result
    return (updated, *result[1:]) if isinstance(result, tuple) else updated


def compact_report(report):
    """Keep plain reports compact, results first, while passing media content through untouched.

    Agents often print only the start of a report. A path further down cost another request.
    """
    if isinstance(report, dict):
        report = {**{key: report[key] for key in _LEADING if key in report}, **report}
        return to_json(report, fallback=str).decode()
    # FastMCP can already have wrapped an unstructured operation in a text block.
    if isinstance(report, list) and len(report) == 1 and getattr(report[0], "type", None) == "text":
        block = report[0]
        if block.text.startswith("{"):
            try:
                data = json.loads(block.text)
            except ValueError:
                return report
            if isinstance(data, dict):
                return [block.model_copy(update={"text": compact_report(data)})]
            return [block.model_copy(update={"text": json.dumps(data, ensure_ascii=False, separators=(",", ":"))})]
    return report


def image_content(data: bytes, mime: str = "image/jpeg"):
    """Encode one image for an MCP response."""
    from mcp.types import ImageContent

    return ImageContent(type="image", mimeType=mime, data=base64.b64encode(data).decode("ascii"))


def with_sheets(result: dict, title: str, caption: str = "each SCENE header is a scene above") -> list:
    """Return a tool result as JSON text followed by its labelled JPEG sheets."""
    from mcp.types import TextContent

    sheets = result.pop("sheets")
    parts: list = [TextContent(type="text", text=json.dumps(result, separators=(",", ":")))]
    for number, sheet in enumerate(sheets, 1):
        parts.append(TextContent(type="text", text=f"{title} sheet {number}: {caption}"))
        parts.append(image_content(sheet))
    return parts


def shot_table(report):
    """Store common shot keys once without rounding source times or omitting review flags."""
    rows = report["shots"]
    if not rows:
        return dict(report, shot_columns=[])
    columns = [key for key in rows[0] if all(key in row for row in rows)]
    values = [[row[key] for key in columns] for row in rows]
    # Optional flags such as no_sound may appear on only a few shots.
    if any(len(row) != len(columns) for row in rows):
        for record, row in zip(values, rows):
            record.append({key: value for key, value in row.items() if key not in columns})
        columns.append("extras")
    return dict(report, shot_columns=columns, shots=values)


_NAMES = {
    "look_song": "inspect_music", "look_shot": "inspect_scene(shot=...)", "look_source": "inspect_scene",
    "prepare_source": "inspect_scene", "plan_song": "plan_cut", "try_cut": "plan_cut(trial_chapter=...)",
    "apply_cut": "preview_edit", "look_final": "review_edit", "separate_audio": "prepare_audio",
    "listen_audio": "review_edit(action='listen')", "revise_dialogue": "prepare_audio(action='revise')",
    "shot_cues": "explore_motion", "segment_mask": "compose_layers(action='segment')",
    "add_adjustment": "compose_layers(action='adjust')", "inspect_frames": "review_edit(action='frames')",
    "analyze_color": "compose_layers(action='color')", "find_lines": "inspect_scene(action='lines')",
}
_PATTERN = re.compile(r"\b(?:" + "|".join(_NAMES) + r")\b")


def agent_names(text):
    """Replace the operation names inside a message with the tools an agent can call."""
    return _PATTERN.sub(lambda match: _NAMES[match.group()], text)


def agent_words(result):
    """Adapt machine guidance without rewriting paths, transcripts or exact problem identifiers."""
    result = dict(result)
    for key in ("ask", "next", "picture_review"):
        if isinstance(result.get(key), str):
            result[key] = agent_names(result[key])
    if isinstance(result.get("picture_review"), dict):
        review = dict(result["picture_review"])
        for key in ("timing", "focus"):
            if isinstance(review.get(key), str):
                review[key] = agent_names(review[key])
        result["picture_review"] = review
    if any("look_shot" in p for p in result.get("problems", []) if isinstance(p, str)):
        result["next"] = "Call inspect_scene(video=..., shot=...) for each unreviewed shot, then plan_cut."
    return result


def plain_error(name, error):
    """Name the tool once and say what a bare missing key means.

    Operations run inside a compact tool, so each layer used to repeat "Error executing tool".
    """
    from mcp.server.fastmcp.exceptions import ToolError

    root = error
    while root.__cause__ is not None:
        root = root.__cause__
    text = re.sub(r"Error executing tool \w+: ", "", str(error))
    if type(root) is KeyError:
        text = f"Missing field or unknown name {root}. Check the arguments."
    return ToolError(f"Error executing tool {name}: {text}")
