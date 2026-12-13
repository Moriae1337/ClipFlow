"""Expose local checks and opt-in model downloads as JSON."""

import json

from clipflow.application.model_setup import prepare_model


def handle_models(args) -> int:
    """Return zero only when all expected model files are present."""
    try:
        result = prepare_model(args.profile, fetch=args.action == "fetch")
    except ImportError as exc:
        result = {"status": "error", "extra": args.profile, "module": exc.name}
    except Exception as exc:
        # Do not print request URLs or credentials from Hub exceptions.
        result = {"status": "error", "profile": args.profile, "error": type(exc).__name__}
    print(json.dumps(result))
    return 0 if result["status"] == "present" else 1
