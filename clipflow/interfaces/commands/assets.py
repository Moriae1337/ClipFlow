"""Configure local asset paths without modifying any library files."""

import json
from pathlib import Path

from clipflow.catalog.cache import catalog_lock
from clipflow.infrastructure.asset_paths import (
    DEFAULTS,
    default_directory,
    read_settings,
    settings_path,
    validate_directory,
)
from clipflow.infrastructure.json_io import write_json_atomic


def _validate(kind: str, path: Path) -> None:
    validate_directory(path)
    if kind == "fonts":
        from clipflow.rendering.shared_fonts import validate_font_directory

        validate_font_directory(path)


def _list() -> dict:
    entries = read_settings()
    result = {}
    for kind in DEFAULTS:
        path = Path(entries[kind]) if kind in entries else default_directory(kind)
        available = False
        if path is not None:
            try:
                _validate(kind, path)
                available = True
            except (OSError, ValueError, RuntimeError):
                pass
        result[kind] = {
            "source": "custom" if kind in entries else "default",
            "path": str(path) if path is not None else None,
            "available": available,
        }
    return result


def handle_assets(args) -> int:
    """List directories or atomically change one override."""
    try:
        if args.action == "list":
            result = _list()
        else:
            file = settings_path()
            with catalog_lock(file, "assets"):
                entries = read_settings()
                if args.action == "set":
                    path = args.path.expanduser().absolute()
                    validate_directory(path)
                    entries[args.kind] = str(path)
                else:
                    entries.pop(args.kind, None)
                write_json_atomic(file, entries)
            result = {"kind": args.kind, "source": "custom" if args.action == "set" else "default"}
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1
    print(json.dumps(result))
    return 0
