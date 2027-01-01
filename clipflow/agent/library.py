"""Create and reuse graphics and effects from Python scripts."""

from collections.abc import Callable
from functools import wraps
from inspect import signature
from typing import Any

from clipflow.core.paths import library_root as root
from clipflow.live.review import journal
from clipflow.picture.effects.custom_library import CustomVFXLibrary as CustomVFXLibrary
from clipflow.picture.graphics import authoring, page_video
from clipflow.picture.overlays.packages import save_graphics_overlay as save_overlay
from clipflow.setup import settings

__all__ = [
    "CustomVFXLibrary", "create_graphics_scene", "prepare_graphics_scene", "render_page", "root", "save_graphics_overlay",
]


def _logged(operation: Callable) -> Callable:
    """Keep workspace operations in Live without recording script code."""
    parameters = signature(operation)

    @wraps(operation)
    def run(*args: object, **kwargs: object) -> Any:
        fields = parameters.bind(*args, **kwargs).arguments
        subject = next((fields[key] for key in ("video", "output", "path", "scene", "slug") if key in fields), None)
        with journal.script_activity(fields["workspace"], operation.__name__, subject):
            settings.apply()
            return operation(*args, **kwargs)

    return run


prepare_graphics_scene = _logged(authoring.prepare_graphics_scene)
save_graphics_overlay = _logged(save_overlay)
create_graphics_scene = _logged(authoring.create_graphics_scene)
render_page = _logged(page_video.render_page)
