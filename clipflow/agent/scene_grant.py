"""Print a host configuration entry for a reviewed scene without executing it."""

import argparse
import json
from pathlib import Path

from clipflow.core.workspace import Workspace
from clipflow.picture.graphics.graphics_revisions import scene_grant, scene_hashes


def main():
    """Generate a grant for `CLIPFLOW_TRUSTED_SCENES` in the process running the edit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--engine", choices=("blender", "hyperframes"), required=True)
    parser.add_argument("--asset", action="append", default=[])
    parser.add_argument("--parameters", type=Path)
    parser.add_argument("--text", action="append", default=[])
    parser.add_argument("--color", action="append", default=[])
    args = parser.parse_args()
    if set(args.text) & set(args.color):
        parser.error("Each control must have a single type")
    controls = dict.fromkeys(args.text, "text") | dict.fromkeys(args.color, "color")
    entry = "scene.py" if args.engine == "blender" else "index.html"
    scene = args.scene.resolve(strict=True)
    files = scene_hashes(Workspace(scene.parent), scene.name, tuple(args.asset), entry)
    values = json.loads(args.parameters.read_bytes()) if args.parameters else {}
    if not isinstance(values, dict):
        parser.error("Parameters must be a JSON object")
    print(json.dumps([scene_grant(entry, files, values, controls)]))


if __name__ == "__main__":
    main()
