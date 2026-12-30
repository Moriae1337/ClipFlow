"""Adapt Antigravity command hooks to ClipFlow's end-of-turn reminders."""

import json
import logging
import sys
from pathlib import Path

from clipflow.core.files import digest_json


def handle(root: Path, data: dict) -> dict:
    """Handle only the first invocation and a normal, idle stop of a top-level turn."""
    conversation = data.get("conversationId")
    if not isinstance(conversation, str) or not conversation:
        return {}
    if data.get("rootConversationId", conversation) != conversation:
        return {}
    event = data.get("hookEventName")
    start = event == "PreInvocation" and data.get("invocationNum") == 0
    stop = (event == "Stop" and data.get("terminationReason") == "NO_TOOL_CALL"
            and data.get("fullyIdle") is True and not data.get("continuationActive") and not data.get("executionNum"))
    if not start and not stop:
        return {}

    from clipflow.live.review import descriptions

    run = digest_json(["antigravity", conversation])
    if start:
        descriptions.turn_started(root, run, track_components=True)
        return {}
    turn = descriptions.finish_turn(root, run)
    if turn is None:
        return {}
    reason = descriptions.stop_reason(root, turn).get("reason")
    if not reason:
        from clipflow.agent import library_offers
        from clipflow.core.workspace import Workspace
        from clipflow.setup import settings

        settings.apply()
        if library_offers.attach(Workspace(root), int(turn.started * 1e9), check_only=True).get("pending"):
            reason = library_offers.STOP_REASON
    return dict(decision="continue", reason=reason) if reason else {}


def main() -> int:
    """Use the hook working directory and never log conversation data."""
    root = Path.cwd()
    try:
        data = json.load(sys.stdin)
        result = handle(root.parent if root.name == ".agents" else root, data) if isinstance(data, dict) else {}
    except Exception as error:  # An optional reminder must never prevent a turn from ending.
        logging.warning("Skipped ClipFlow hook (%s)", type(error).__name__)
        result = {}
    print(json.dumps(result))
    return 0
