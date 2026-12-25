"""Run inside background Blender with a private, parent-owned command pipe."""

import json
import runpy
import sys
from pathlib import Path

helpers = runpy.run_path(str(Path(__file__).with_name("scene_runtime.py")))


def _preview(bpy, request):
    """Restore the original scene settings before any subsequent edit or save."""
    scene = bpy.context.scene
    render = scene.render
    frame = scene.frame_current
    saved = []

    def set_value(owner, name, value):
        saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    try:
        set_value(render, "resolution_percentage", 100)
        set_value(render, "resolution_x", request["width"])
        set_value(render, "resolution_y", request["height"])
        set_value(render, "use_file_extension", True)
        set_value(render, "filepath", "")
        image = render.image_settings
        # Setting the format can implicitly reset both depth and channels.
        saved.extend((image, key, getattr(image, key)) for key in ("color_depth", "color_mode", "file_format"))
        image.file_format = "PNG"
        image.color_mode = "RGBA"
        image.color_depth = "8"
        if render.engine == "CYCLES":
            set_value(scene.cycles, "samples", min(4, scene.cycles.samples))
        for tree in [getattr(scene, "compositing_node_group", None),
                     getattr(scene, "node_tree", None), *bpy.data.node_groups]:
            if tree:
                for node in tree.nodes:
                    if node.type == "OUTPUT_FILE" and not node.mute:
                        set_value(node, "mute", True)
        for index, number in enumerate(request["frames"]):
            scene.frame_set(number)
            render.filepath = str(Path(request["folder"]) / f"{index:06d}.png")
            if "FINISHED" not in bpy.ops.render.render(write_still=True):
                raise RuntimeError("Draft render interrupted")
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)
        scene.frame_set(frame)


def main():
    """Run commands from the command file each time ClipFlow asks, until it closes the input."""
    import bpy

    folder = Path(sys.argv[sys.argv.index("--") + 1])
    for line in sys.stdin:
        if line.strip() != "run":
            break
        request = json.loads((folder / "command.json").read_bytes())
        action = request["action"]
        try:
            if action == "open":
                if Path(bpy.data.filepath).resolve() != Path(request["blend"]).resolve():
                    raise ValueError("Unexpected scene loaded")
            elif action == "edit":
                helpers["_apply"](bpy, request["changes"])
                bpy.ops.file.make_paths_absolute()
                bpy.ops.wm.save_as_mainfile(filepath=request["save"], relative_remap=False, copy=True)
            elif action in ("frame", "draft"):
                _preview(bpy, request)
            elif action != "inspect":
                raise ValueError("Unknown session command")
            result = {"inspection": helpers["_inspect"](bpy, request)}
            payload = json.dumps(result, allow_nan=False)
        except Exception as error:
            payload = json.dumps({"error": str(error)[:2000]})
        tmp = folder / "pending.json"
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(folder / "reply.json")


if __name__ == "__main__":
    main()
