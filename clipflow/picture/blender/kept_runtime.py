"""Hand Blender the frames that are already finished before a scene script runs."""

import os
import sys
from pathlib import Path

import bpy
from bpy.app.handlers import persistent

arguments = sys.argv[sys.argv.index("--") + 1:]
output = Path(arguments[arguments.index("--output") + 1])


@persistent
def skip_finished(*_):
    """Let an animation skip existing files, whatever file or settings the script loads."""
    for scene in bpy.data.scenes:
        scene.render.use_overwrite = False
    kept, frames = output / "kept", output / "frames"
    # The script creates its own frames folder, so the files wait beside it until then.
    if kept.is_dir() and frames.is_dir():
        for path in list(kept.iterdir()):
            os.replace(path, frames / path.name)


@persistent
def save_default(*_):
    """Keep the setting out of the saved scene, where a later manual render would skip frames."""
    for scene in bpy.data.scenes:
        scene.render.use_overwrite = True


bpy.app.handlers.save_pre.append(save_default)
for moment in ("save_post", "load_post", "frame_change_post", "depsgraph_update_post"):
    getattr(bpy.app.handlers, moment).append(skip_finished)
