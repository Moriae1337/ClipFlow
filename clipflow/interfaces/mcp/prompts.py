"""Exact workflow instructions advertised to connected MCP clients."""

SERVER_INSTRUCTIONS = (
    "Start an edit, then poll get_edit_status. When awaiting_model, read get_model_request, "
    "inspect its scene cards with get_scene_card, and submit JSON matching its response_schema. "
    "Repeat for every request, including repairs. You supply creative model answers. "
    "Catalog retrieval and musical timing are the only editing path. "
    "After completion, render_edit or inspect_edit. Inputs must be workspace media files."
)
