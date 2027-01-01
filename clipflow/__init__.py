"""ClipFlow — Video editing tools for agents."""

import os
from importlib import import_module
from typing import Any

# NumPy and SciPy each reserve about 30 MB per math thread, 1 GB per process on 16 cores, although four threads are
# as fast here. With several processes open Windows then refuses memory. The value is read when NumPy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

__version__ = "0.1.0"

# The CLI, workers and model processes import this package too. Load only what a script uses.
_MODULES = {
    "fx": "clipflow.picture.effects.basic",
    "sfx": "clipflow.sound.effects",
    "afx": "clipflow.sound.processing",
    "library": "clipflow.agent.library",
}
_FUNCTIONS = {
    "Edit": "clipflow.agent.edit",
    "open_workspace": "clipflow.agent.edit",
    "mask_frames": "clipflow.agent.edit",
    "StagingDirectory": "clipflow.core.files",
    "frame_format": "clipflow.agent.project",
    "deliver": "clipflow.agent.project",
    "effect": "clipflow.picture.effects.single_frame",
    "effect_index": "clipflow.picture.effects.single_frame",
    "VFXContext": "clipflow.core.contracts.effects.custom_vfx",
    "VFXParams": "clipflow.core.contracts.effects.custom_vfx",
    "check_custom_vfx": "clipflow.picture.effects.custom_runtime",
    "echo": "clipflow.picture.effects.temporal",
    "pixel_motion_blur": "clipflow.picture.effects.temporal",
    "trails": "clipflow.picture.effects.temporal",
    "analyze_color": "clipflow.picture.rendering.color",
    "create_graphics_scene": "clipflow.agent.library",
    "prepare_graphics_scene": "clipflow.agent.library",
    "render_page": "clipflow.agent.library",
}
__all__ = [*_MODULES, *_FUNCTIONS]


def __getattr__(name: str) -> Any:
    """Resolve public script helpers on first use."""
    if name in _MODULES:
        value = import_module(_MODULES[name])
    elif name in _FUNCTIONS:
        value = getattr(import_module(_FUNCTIONS[name]), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy exports in Python completion."""
    return sorted(set(globals()) | set(__all__))
