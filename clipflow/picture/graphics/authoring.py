"""Prepare editable graphics drafts for the existing confirmed MCP render path."""

import json
import shutil
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from typing import Literal

from clipflow.core.files import StagingDirectory, direct
from clipflow.core.workspace import Workspace

Engine = Literal["blender", "hyperframes"]
_ENTRY = {"blender": "scene.py", "hyperframes": "index.html"}


def _options(workspace, scene, engine, source_id, width, height, fps, duration_frames, parameters, assets):
    ws = Workspace(Path(workspace))
    root = direct(ws.root / scene)
    if not root.is_relative_to(ws.root) or root == ws.root:
        raise ValueError("Use a dedicated scene directory inside the workspace")
    if engine not in _ENTRY or not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Supply a source ID and a supported graphics engine")
    if any(type(n) is not int or n < 1 for n in (width, height, duration_frames)):
        raise ValueError("Expected positive integer dimensions and duration")
    if type(fps) not in (int, Fraction) or not 1 <= fps <= 240:
        raise ValueError("Use an integer or Fraction frame rate from 1 to 240")
    if not isinstance(parameters, dict) or not all(isinstance(k, str) for k in parameters):
        raise ValueError("Expected named graphics parameters")
    controls = json.loads(json.dumps(parameters, allow_nan=False))
    return root, dict(
        engine=engine, source_id=source_id, scene=root.relative_to(ws.root).as_posix(),
        width=width, height=height, fps_num=fps.numerator, fps_den=fps.denominator,
        duration_frames=duration_frames, parameters=controls, assets=list(assets),
    )


def prepare_graphics_scene(
    workspace: str | Path, scene: str, *, engine: Engine, source_id: str,
    width: int, height: int, fps: int | Fraction, duration_frames: int,
    parameters: dict, assets: tuple[str, ...] | list[str] = (),
) -> dict:
    """Check an existing script and declared local inputs without running or changing them.

    Returns:
        JSON options for design_graphics.render. Asset paths are relative to the scene.
    """
    if not isinstance(assets, (list, tuple)):
        raise ValueError("Supply a list of scene-relative asset names")
    root, options = _options(workspace, scene, engine, source_id, width, height, fps,
                             duration_frames, parameters, assets)
    seen = set()
    missing = []
    for name in [_ENTRY[engine], *assets]:
        if not isinstance(name, str) or not name:
            raise ValueError("Expected a relative asset path")
        path = PureWindowsPath(name)
        if (path.anchor or ":" in name or path.as_posix() != name or ".." in path.parts
                or name.casefold() in seen):
            raise ValueError(f"Unsafe or duplicate graphics input: {name}")
        seen.add(name.casefold())
        if not direct(root / name).is_file():
            missing.append(name)
    if missing:
        raise FileNotFoundError("Missing graphics inputs: " + ", ".join(missing))
    return options


def create_graphics_scene(
    workspace: str | Path, scene: str, *, engine: Engine, source_id: str,
    width: int, height: int, fps: int | Fraction, duration_frames: int,
    gsap: str | Path | None = None,
) -> dict:
    """Create a new animated scene and return its MCP render options.

    Args:
        gsap: Explicit local GSAP script to copy for HyperFrames.

    Raises:
        FileExistsError: The destination already exists.
    """
    blender = engine == "blender"
    controls = {"size": 0.7} if blender else {"title": "SIGNAL", "ink": "#ffb647"}
    root, options = _options(workspace, scene, engine, source_id, width, height, fps,
                             duration_frames, controls, [] if blender else ["gsap.min.js"])
    if root.exists():
        raise FileExistsError(root)
    if not blender and (not gsap or not Path(gsap).is_file()):
        raise FileNotFoundError("Supply gsap with a trusted local gsap.min.js file")
    root.parent.mkdir(parents=True, exist_ok=True)
    with StagingDirectory(dir=root.parent) as tmp:
        draft = Path(tmp) / "draft"
        draft.mkdir()
        if blender:
            text = _BLENDER.format(width=width, height=height, count=duration_frames,
                                   rate=round(fps), base=float(round(fps) / fps))
        else:
            assert gsap is not None
            shutil.copyfile(gsap, draft / "gsap.min.js")
            text = _HTML.format(width=width, height=height, seconds=float(duration_frames / fps))
        (draft / _ENTRY[engine]).write_text(text, encoding="utf8")
        draft.rename(root)
    return options


_BLENDER = '''import argparse
import json
import sys
from pathlib import Path

import bpy

parser = argparse.ArgumentParser()
parser.add_argument("--parameters", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--mode", choices=("preview", "final"), required=True)
parser.add_argument("--frames")
parser.add_argument("--scale-percent", type=int, default=100)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
controls = json.loads(args.parameters.read_bytes())
scene = bpy.context.scene
scene.frame_end = {count}
scene.render.resolution_x, scene.render.resolution_y = {width}, {height}
scene.render.fps, scene.render.fps_base = {rate}, {base}
scene.render.resolution_percentage = args.scale_percent
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.engine = "CYCLES"
scene.cycles.samples = 8
scene.cycles.use_denoising = False

# Replace this block with the artwork. Keep the camera and light or supply your own.
cube = scene.objects["Cube"]
cube.scale = (controls["size"],) * 3
cube.keyframe_insert(data_path="rotation_euler", frame=1)
cube.rotation_euler.z = 1.2
cube.keyframe_insert(data_path="rotation_euler", frame=scene.frame_end)
scene.frame_set(1)

frames = args.output / "frames"
frames.mkdir()
if args.mode == "preview":
    for frame in map(int, args.frames.split(",")):
        scene.frame_set(frame)
        scene.render.filepath = str(frames / f"frame_{{frame:06d}}.png")
        bpy.ops.render.render(write_still=True)
else:
    scene.render.filepath = "//frames/frame_######"
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output / "scene.blend"))
    bpy.ops.render.render(animation=True)
'''

_HTML = '''<!doctype html>
<html lang="en" data-composition-variables='[
  {{"id":"title","type":"string","label":"Title","default":"SIGNAL"}},
  {{"id":"ink","type":"color","label":"Ink","default":"#ffb647"}}
]'>
<head>
  <meta charset="utf-8">
  <script src="./gsap.min.js"></script>
  <style>
    body {{ margin: 0; background: transparent; overflow: hidden }}
    main {{ display: grid; place-items: center; width: {width}px; height: {height}px }}
    #title {{ font: 900 12vw sans-serif; letter-spacing: .04em }}
  </style>
</head>
<body>
  <main data-composition-id="main" data-start="0" data-duration="{seconds}"
        data-width="{width}" data-height="{height}">
    <div id="title" class="clip" data-start="0" data-duration="{seconds}" data-track-index="0"></div>
  </main>
  <script>
    const controls = window.__hyperframes.getVariables();
    const title = document.getElementById("title");
    title.textContent = controls.title;
    title.style.color = controls.ink;
    const tl = gsap.timeline({{ paused: true }});
    tl.fromTo(title, {{scale: 0.55}}, {{scale: 1, duration: {seconds}, ease: "power2.out"}});
    window.__timelines = window.__timelines || {{}};
    window.__timelines.main = tl;
    tl.seek(0);
  </script>
</body>
</html>
'''
