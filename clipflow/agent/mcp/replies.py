"""Shape what a tool returns: compact JSON and labelled pictures."""

import base64
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mcp.types import ImageContent

Reply = list  # Content blocks of one tool result. No tool declares structured output.


def compact_blocks(parts: Reply) -> Reply:
    """Remove FastMCP indentation without changing media or numeric literals."""
    updated = None
    for index, part in enumerate(parts):
        if part.type != "text" or not part.text.startswith(("{\n", "[\n")):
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
    return parts if updated is None else updated


def image_content(data: bytes) -> "ImageContent":
    """Encode one JPEG for an MCP response."""
    from mcp.types import ImageContent

    return ImageContent(type="image", mimeType="image/jpeg", data=base64.b64encode(data).decode("ascii"))


def with_sheets(result: dict, title: str, caption: str) -> list:
    """Return a tool result as JSON text followed by its labelled JPEG sheets."""
    from mcp.types import TextContent

    sheets = result.pop("sheets")
    parts: list = [TextContent(type="text", text=json.dumps(result, separators=(",", ":")))]
    for number, sheet in enumerate(sheets, 1):
        parts.append(TextContent(type="text", text=f"{title} sheet {number}: {caption}"))
        parts.append(image_content(sheet))
    return parts
