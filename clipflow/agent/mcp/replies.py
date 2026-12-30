"""Shape what a tool returns: compact JSON, labelled pictures and tool names the agent knows."""

import base64
import json
import re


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


_NAMES = {
    "separate_audio": "prepare_audio",
    "segment_mask": "edit_visuals(action='segment')", "find_lines": "prepare_audio(action='lines')",
}
_PATTERN = re.compile(r"\b(?:" + "|".join(_NAMES) + r")\b")


def agent_names(text):
    """Replace the operation names inside a message with the tools an agent can call."""
    return _PATTERN.sub(lambda match: _NAMES[match.group()], text)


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
