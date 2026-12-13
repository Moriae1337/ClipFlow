"""Expose local checks and opt-in model downloads as JSON."""

import json

from clipflow.application.model_setup import model_report


def handle_models(args) -> int:
    """Return zero only when all expected model files are present."""
    result = model_report(args.profile, fetch=args.action == "fetch")
    print(json.dumps(result))
    return 0 if result["status"] == "present" else 1
