"""Prepare editable graphics drafts for local rendering."""

import json
import shutil
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from clipflow.core.files import StagingDirectory, direct
from clipflow.core.workspace import Workspace
from clipflow.picture.graphics.tools import installed_gsap

Engine = Literal["blender", "hyperframes"]
_ENTRY = {"blender": "scene.py", "hyperframes": "index.html"}


def _options(
    workspace: str | Path, scene: str, engine: Engine, source_id: str, width: int, height: int, fps: int | Fraction,
    duration_frames: int, parameters: dict, assets: Sequence[str],
) -> tuple[Path, dict[str, Any]]:
    """Check the settings of a scene and return its folder with them."""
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
        Scene settings for local rendering. Asset paths are relative to the scene.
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


def _fill(template: str, **values: object) -> str:
    """Replace every `@name@` in the template."""
    for name, value in values.items():
        template = template.replace(f"@{name}@", str(value))
    return template


def create_graphics_scene(
    workspace: str | Path, scene: str, *, engine: Engine, source_id: str,
    width: int, height: int, fps: int | Fraction, duration_frames: int,
    gsap: str | Path | None = None,
) -> dict:
    """Create a new animated scene and return its local render settings.

    Args:
        gsap: Local GSAP script to copy for HyperFrames. The installed one is used by default.

    Raises:
        FileExistsError: The destination already exists.
    """
    blender = engine == "blender"
    controls = {"text": "SIGNAL"} if blender else {"title": "SIGNAL"}
    root, options = _options(workspace, scene, engine, source_id, width, height, fps,
                             duration_frames, controls, [] if blender else ["gsap.min.js"])
    if root.exists():
        raise FileExistsError(root)
    if not blender and gsap is None:
        gsap = installed_gsap()
    if not blender and (not gsap or not Path(gsap).is_file()):
        raise FileNotFoundError("Supply gsap with a trusted local gsap.min.js file")
    root.parent.mkdir(parents=True, exist_ok=True)
    with StagingDirectory(dir=root.parent) as tmp:
        draft = Path(tmp) / "draft"
        draft.mkdir()
        if blender:
            text = _fill(_BLENDER, width=width, height=height, count=duration_frames,
                         rate=round(fps), base=float(round(fps) / fps))
        else:
            assert gsap is not None
            shutil.copyfile(gsap, draft / "gsap.min.js")
            text = _fill(_HTML, width=width, height=height, seconds=float(duration_frames / fps))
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

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
render = scene.render
scene.frame_start, scene.frame_end = 1, @count@
render.resolution_x, render.resolution_y = @width@, @height@
render.fps, render.fps_base = @rate@, @base@
render.resolution_percentage = args.scale_percent
render.film_transparent = True
render.image_settings.file_format, render.image_settings.color_mode = "PNG", "RGBA"
render.use_persistent_data = True  # Keep geometry and shaders between frames.
# EEVEE is fast. Use CYCLES with 32 or more samples for glass, mirrors and bounced light.
names = render.bl_rna.properties["engine"].enum_items.keys()
render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in names else "BLENDER_EEVEE"
scene.eevee.taa_render_samples = 32

# Artwork: this only shows the parts. Design your own.
def add(name, data, place, turn=(0, 0, 0)):
    item = bpy.data.objects.new(name, data)
    item.location, item.rotation_euler = place, turn
    scene.collection.objects.link(item)
    return item


text = bpy.data.curves.new("Title", "FONT")
text.body, text.align_x, text.align_y = controls["text"], "CENTER", "CENTER"
text.extrude, text.bevel_depth = 0.12, 0.015
metal = bpy.data.materials.new("Metal")
metal.use_nodes = True
shader = next(node for node in metal.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
shader.inputs["Metallic"].default_value, shader.inputs["Roughness"].default_value = 1, 0.3
text.materials.append(metal)
title = add("Title", text, (0, 0, 0), (1.57, 0, 0))
bpy.context.view_layer.update()
title.scale = (4.4 / max(title.dimensions.x, 0.01),) * 3  # Any text fits the width.

for name, place, turn, watts in (("Key", (-3, -5, 3), (1.05, 0, -0.55), 900), ("Rim", (3, 3, 3), (-0.8, 0, -0.75), 500)):
    lamp = bpy.data.lights.new(name, "AREA")
    lamp.energy, lamp.size = watts, 3
    add(name, lamp, place, turn)
lens = bpy.data.cameras.new("Camera")
lens.sensor_fit = "HORIZONTAL"
scene.camera = add("Camera", lens, (0, -8, 0), (1.57, 0, 0))

for frame, angle in ((1, -0.5), (scene.frame_end, 0.3)):
    title.rotation_euler.z = angle
    title.keyframe_insert("rotation_euler", frame=frame)
# End of the artwork.

frames = args.output / "frames"
frames.mkdir(exist_ok=True)
if args.mode == "preview":
    for frame in map(int, args.frames.split(",")):
        scene.frame_set(frame)
        render.filepath = str(frames / f"frame_{frame:06d}.png")
        bpy.ops.render.render(write_still=True)
else:
    render.filepath = "//frames/frame_######"
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output / "scene.blend"))
    bpy.ops.render.render(animation=True)
'''

_HTML = '''<!doctype html>
<html lang="en" data-composition-variables='[
  {"id":"title","type":"string","label":"Title","default":"SIGNAL"}
]'>
<head>
  <meta charset="utf-8">
  <script src="./gsap.min.js"></script>
  <style>
    body { margin: 0; background: transparent; overflow: hidden }
    main { display: grid; place-items: center; width: @width@px; height: @height@px }
    #title { display: flex; font: 900 12vw/1 sans-serif; color: #fff }
    #title span { display: block; white-space: pre }
  </style>
</head>
<body>
  <main data-composition-id="main" data-start="0" data-duration="@seconds@"
        data-width="@width@" data-height="@height@">
    <div id="title" class="clip" data-start="0" data-duration="@seconds@" data-track-index="0"></div>
  </main>
  <script>
    // This only shows the parts. Design your own.
    const title = document.getElementById("title"), end = @seconds@, pace = Math.min(1, end / 2);
    for (const letter of window.__hyperframes.getVariables().title) {
      title.append(Object.assign(document.createElement("span"), {textContent: letter}));
    }
    title.style.fontSize = 12 * Math.min(1, innerWidth * .9 / title.offsetWidth) + "vw";
    const tl = gsap.timeline({ paused: true });
    // Move only transform and opacity, so the page is not laid out again. Enter, hold, leave.
    tl.from(title.children, {y: 40, opacity: 0, duration: .5 * pace, stagger: {amount: .2 * pace}, ease: "power3.out"}, 0)
      .to(title, {opacity: 0, duration: .3 * pace, ease: "power1.in"}, end - .35 * pace);
    window.__timelines = window.__timelines || {};
    window.__timelines.main = tl;
    tl.seek(0);
  </script>
</body>
</html>
'''
