"""Prepare Cycles inside Blender before a scene script runs."""

import bpy
from bpy.app.handlers import persistent


@persistent
def keep_scene(scene, *_):
    """Keep geometry and shaders in memory between frames, whatever file or settings the script loads."""
    scene.render.use_persistent_data = True


def pick_card():
    """Send Cycles to the first graphics card it supports, leaving scene and user settings alone."""
    try:
        import _cycles

        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            if any(device[1] == kind for device in _cycles.available_devices(kind)) and _cycles.set_device_override(kind):
                return kind
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        pass
    return "CPU"


card = pick_card()
if card != "CPU":
    # Rebuilding the scene for every frame would cost more than the card saves on simple titles.
    bpy.app.handlers.render_init.append(keep_scene)
print("CLIPFLOW_DEVICE=" + card, flush=True)
