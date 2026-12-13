"""Manage named workspaces from the local CLI."""

import json

from clipflow.application.workspaces import add_workspace, list_workspaces, remove_workspace


def handle_workspace(args) -> int:
    """Print a JSON result for the requested registration operation."""
    try:
        if args.action == "list":
            result = {"workspaces": list_workspaces()}
        elif args.action == "add":
            root = add_workspace(args.name, args.path)
            result = {"status": "registered", "name": args.name, "path": str(root)}
        else:
            remove_workspace(args.name)
            result = {"status": "removed", "name": args.name}
    except (OSError, RuntimeError, ValueError) as error:
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1
    print(json.dumps(result))
    return 0
