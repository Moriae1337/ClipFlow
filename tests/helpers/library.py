"""Build sample projects for tests that save and share library items."""

import asyncio
import importlib.util
import json
import subprocess
import sys
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import soundfile as sf

from clipflow import sdk
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.python.python_library import CustomVFXLibrary
from clipflow.picture.overlays.packages import save_overlay_generator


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


def sfx_projects(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        sf.write(tmp_path / name / "base.wav", np.zeros((96000, 2)), 48000)
    return Workspace(tmp_path / "first"), Workspace(tmp_path / "second")


def load(path):
    spec = importlib.util.spec_from_file_location("strike", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render


def draft(ws, pitch=125, **kwargs):
    src = ws.root / "strike.py"
    src.write_text("""import numpy as np
def render(sample_rate, seed, pitch):
    t = np.arange(9600) / sample_rate
    return np.sin(2 * np.pi * pitch * t) * np.exp(-40 * (t - .08)**2)
""")
    return sdk.render_sfx_draft(ws.root, load(src), {"pitch": pitch}, title="Low bell",
                                description="Rounded strike", tags=["metal", "bell"], **kwargs)


SOURCE = """
import numpy as np
from clipflow.core.contracts.effects.custom_vfx import VFXParams

class Settings(VFXParams):
    value: float = 0.4

def render(ctx, params):
    return np.full((ctx.height, ctx.width, 4), params.value, np.float32)
"""


def overlay_studio(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(data))
    root = tmp_path / "project"
    root.mkdir()
    source = root / "custom.py"
    source.write_text(SOURCE)
    spec = importlib.util.spec_from_file_location("sample_overlay", source)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)

    def save(value=0.4, personal=True, slug="simple"):
        return save_overlay_generator(
            root,
            slug,
            source=source,
            render=mod.render,
            params=mod.Settings(value=value),
            width=32,
            height=16,
            fps=Fraction(24000, 1001),
            frame_count=3,
            title="Warm light",
            description="A rising wash",
            tags=["warm"],
            blend_mode="screen",
            personal=personal,
        )

    return Workspace(root), save


TEXT = "# Night drive\n\nA calm road turns into a rush.\n\n## Traits\n"


def style_projects(tmp_path, monkeypatch):
    """Open two projects that share one library."""
    from clipflow.agent.mcp.server import create_server

    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "data/library"))
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    sound = tmp_path / "data/sfxs/hits/deep hit 2.wav"
    sound.parent.mkdir(parents=True)
    sound.write_bytes(b"sound")
    roots = [tmp_path / name for name in ("first", "second")]
    for root in roots:
        root.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x64:r=24:d=0.25",
                    "-pix_fmt", "yuv420p", str(roots[0] / "preview.mp4")], check=True)
    return [(root, create_server(SimpleNamespace(workspace=Workspace(root)))) for root in roots]


def call(server, action, *, tool="compose_layers", **options):
    reply = asyncio.run(server.call_tool(tool, dict(action=action, options=options)))
    return json.loads(reply[0].text)
