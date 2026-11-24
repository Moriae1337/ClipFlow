"""Exact workflow instructions advertised to connected MCP clients."""

SERVER_INSTRUCTIONS = (
    "For a whole song or any music longer than 40 s, call start_song_edit(video, audio, brief): one job "
    "maps the source, plans chapters, edits each one, joins and renders them. Use start_edit only for "
    "short clips. Start an edit, then poll get_edit_status. When awaiting_model, prefer get_model_requests: it "
    "returns a pending request with one labelled sheet image; each SCENE header is the scene_id. "
    "After the first request of a schema, pass include_schema=false. Answer with submit_model_responses. "
    "get_model_request, get_scene_card and submit_model_response remain for one request at a time. "
    "Inspect every scene before answering and submit JSON matching each response_schema. "
    "Repeat for every request, including repairs. You supply creative model answers. "
    "Answer each request yourself from its own text and images: do not write or run code, scripts or "
    "notebooks to analyze it, and do not read workspace files instead; ClipFlow does the arithmetic and checks. "
    "Catalog retrieval and musical timing are the only editing path. "
    "After completion, render_edit or inspect_edit. Inputs must be workspace media files. "
    "During start_song_edit, outputs.chapters_ready grows as chapters finish: show each new chapter's "
    "preview to the user and ask what to change; keep answering requests meanwhile. "
    "If the user writes while a song edit runs, reply briefly, then keep answering requests until the job completes."
)
