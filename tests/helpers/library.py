"""Build sample projects for tests that save and share library items."""

import av
import numpy as np

from clipflow.core.workspace import Workspace
from clipflow.picture.effects.custom_library import CustomVFXLibrary
from clipflow.picture.overlays.packages import save_graphics_overlay


def vfx_project(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_LIBRARY_DIR", raising=False)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "first"
    root.mkdir()
    (root / "sample.py").write_text(
        "raise RuntimeError('Do not import this module')\ndef render(frame, ctx, params): return frame\n"
    )
    with av.open(str(root / "demo.mp4"), "w") as movie:
        stream = movie.add_stream("libx264", rate=30)
        stream.width, stream.height = 64, 32
        image = av.VideoFrame.from_ndarray(np.zeros((32, 64, 3), np.uint8), format="rgb24")
        movie.mux(stream.encode(image))
        movie.mux(stream.encode())
    return CustomVFXLibrary(root)


def save(library, slug="wave", **overrides):
    args = dict(
        source="sample.py", preview="demo.mp4", name=" Wave ", description="Grid ripple", tags=["grid"]
    )
    return library.save(slug, **(args | overrides))


def overlay_studio(tmp_path, monkeypatch):
    """Return a workspace and a function that saves a graphic as an overlay in it."""
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "project"
    root.mkdir()
    with av.open(str(root / "light.mov"), "w") as movie:
        stream = movie.add_stream("png", rate=24)
        stream.width, stream.height, stream.pix_fmt = 32, 16, "rgba"
        image = av.VideoFrame.from_ndarray(np.full((16, 32, 4), 127, np.uint8), format="rgba")
        movie.mux(stream.encode(image))
        movie.mux(stream.encode())

    def save():
        return save_graphics_overlay(root, "simple", media="light.mov", title="Warm light", description="A rising wash",
                                     tags=["warm"], blend_mode="screen")

    return Workspace(root), save
