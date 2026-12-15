"""Inspect, copy and render a native scene inside Blender's embedded Python."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path


def _animation(obj):
    """Collect direct animation on an object and its data block."""
    spans = []
    animated = False
    for block in (obj, obj.data):
        data = getattr(block, "animation_data", None)
        if not data:
            continue
        if data.action:
            spans.append([round(v) for v in data.action.frame_range])
        animated |= bool(data.action or data.drivers or data.nla_tracks)
    return animated, spans


def _framing(scene, obj):
    """Estimate camera coverage from projected local bounds, ignoring occlusion."""
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    camera = scene.camera
    if not camera or camera.type != "CAMERA" or camera.data.type not in {"PERSP", "ORTHO"}:
        return None
    if obj.type not in {"MESH", "FONT", "CURVE", "SURFACE", "META"}:
        return None
    points = [world_to_camera_view(scene, camera, obj.matrix_world @ Vector(v)) for v in obj.bound_box]
    if not points or not all(math.isfinite(n) for p in points for n in p):
        return None
    x, y, z = zip(*points)
    if max(z) < camera.data.clip_start or min(z) > camera.data.clip_end:
        return "outside_depth_range"
    if min(z) < camera.data.clip_start:
        return "crosses_near_plane"
    if max(x) < 0 or max(y) < 0 or min(x) > 1 or min(y) > 1:
        return "outside_frame"
    if min(x) < 0 or min(y) < 0 or max(x) > 1 or max(y) > 1:
        return "crosses_edge"
    return "inside_frame"


def _describe(scene, obj):
    animated, spans = _animation(obj)
    result = {
        "name": obj.name,
        "type": obj.type,
        "location": list(obj.location),
        "dimensions": list(obj.dimensions),
        "scale": list(obj.scale),
        "projected_bounds": _framing(scene, obj),
        "materials": [s.material.name for s in obj.material_slots[:8] if s.material],
        "material_slots": len(obj.material_slots),
        "animated": animated,
        "action_ranges": spans,
        "hidden_render": obj.hide_render,
    }
    mat = obj.active_material
    if mat and mat.node_tree:
        node = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if node:
            socket = node.inputs["Base Color"]
            result["base_color"] = "linked" if socket.is_linked else list(socket.default_value)
    if obj.type == "FONT":
        result.update(text=obj.data.body[:160], extrusion=obj.data.extrude, bevel=obj.data.bevel_depth)
    elif obj.type == "LIGHT":
        result.update(energy=obj.data.energy, color=list(obj.data.color), light_type=obj.data.type)
    elif obj.type == "CAMERA":
        result.update(lens_mm=obj.data.lens, camera_type=obj.data.type)
    return result


def _suggest(scene):
    """Prefer marked events and midpoints of short actions over evenly spaced samples."""
    start, end = scene.frame_start, scene.frame_end
    frames = {start, end}
    markers = sorted({m.frame for m in scene.timeline_markers if start <= m.frame <= end})
    frames.update(markers[:6])
    spans = set()
    for obj in scene.objects:
        for first, last in _animation(obj)[1]:
            if start <= first < last <= end and (first, last) != (start, end):
                spans.add((first, last))
    for first, last in sorted(spans, key=lambda pair: (pair[1] - pair[0], pair)):
        if len(frames) >= 9:
            break
        frames.update([first, (first + last) // 2, last])
    if len(frames) < 3:
        frames.add((start + end) // 2)
    return sorted(frames)


def _inspect(bpy, args):
    """Return a bounded page, scene-wide counts and diagnostic evidence."""
    s = bpy.context.scene
    r = s.render
    if args.get("frame") is not None:
        if not s.frame_start <= args["frame"] <= s.frame_end:
            raise ValueError("Requested frame outside scene")
        s.frame_set(args["frame"])
    query = args.get("query", "").casefold()
    kind = args.get("object_type", "").upper()
    offset, limit = args.get("offset", 0), args.get("limit", 16)
    objects = sorted(s.objects, key=lambda o: (o.name.casefold(), o.name))
    matches = [
        o
        for o in objects
        if (not kind or o.type == kind)
        and (
            query in o.name.casefold()
            or any(slot.material and query in slot.material.name.casefold() for slot in o.material_slots)
        )
    ]
    files = sorted(set(bpy.utils.blend_paths(absolute=True, packed=False)))
    missing = [Path(path).name[:160] for path in files if not Path(path).is_file()]
    warnings = []
    if not s.camera or s.camera.type != "CAMERA":
        warnings.append("missing_camera")
    if s.frame_start != 1 or s.frame_step != 1:
        warnings.append("unsupported_frame_grid")
    if missing:
        warnings.append("missing_external_files")
    if not any(o.type not in ("LIGHT", "CAMERA", "EMPTY") and not o.hide_render for o in objects):
        warnings.append("no_visible_geometry")
    if r.use_border:
        warnings.append("render_border_enabled")
    if getattr(s, "compositing_node_group", None) and r.use_compositing:
        warnings.append("check_compositor_output")
    if not 1 <= r.fps / r.fps_base <= 240:
        warnings.append("unsupported_frame_rate")
    if r.use_multiview:
        warnings.append("multiview_enabled")
    return {
        "blender_version": bpy.app.version_string,
        "scene": s.name,
        "frame": s.frame_current,
        "frame_start": s.frame_start,
        "frame_end": s.frame_end,
        "frame_step": s.frame_step,
        "fps": r.fps,
        "fps_base": r.fps_base,
        "transparent_film": r.film_transparent,
        "width": r.resolution_x * r.resolution_percentage // 100,
        "height": r.resolution_y * r.resolution_percentage // 100,
        "camera": s.camera.name if s.camera else None,
        "object_count": len(objects),
        "type_counts": dict(Counter(o.type for o in objects)),
        "match_count": len(matches),
        "offset": offset,
        "next_offset": offset + limit if offset + limit < len(matches) else None,
        "objects": [_describe(s, o) for o in matches[offset : offset + limit]],
        "materials": sorted(m.name for m in bpy.data.materials)[:32],
        "material_count": len(bpy.data.materials),
        "cameras": [o.name for o in objects if o.type == "CAMERA"][:16],
        "lights": [o.name for o in objects if o.type == "LIGHT"][:16],
        "external_files": [Path(path).name[:160] for path in files[:32]],
        "external_count": len(files),
        "missing_files": missing[:32],
        "missing_count": len(missing),
        "warnings": warnings,
        "suggested_frames": _suggest(s),
    }


def _material(obj):
    """Isolate the target material from objects sharing it."""
    if not obj.active_material:
        raise ValueError(f"Missing active material on {obj.name}")
    if obj.active_material.users > 1:
        obj.active_material = obj.active_material.copy()
    mat = obj.active_material
    nodes = [n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"] if mat.node_tree else []
    if len(nodes) != 1:
        raise ValueError("Expected a single Principled BSDF in the active material")
    return mat, nodes[0].inputs["Base Color"]


def _edit(scene, change):
    """Apply only named properties, keeping unrelated objects and keys intact."""
    targets = [obj for obj in scene.objects if obj.name == change["object"]]
    if not targets:
        raise ValueError(f"Unknown scene object: {change['object']}")
    if len(targets) != 1:
        raise ValueError("Ambiguous object name")
    obj = targets[0]
    if obj.library:
        raise ValueError("Make linked objects local before editing")
    frame = change.get("frame")
    if frame is not None:
        if not scene.frame_start <= frame <= scene.frame_end:
            raise ValueError("Keyframe outside scene")
        scene.frame_set(frame)
    for key, value in change.items():
        if key in ("object", "frame"):
            continue
        if key in ("location", "scale", "hide_render"):
            target, prop = obj, key
        else:
            if not obj.data:
                raise ValueError(f"No data block for {key}")
            if obj.data.users > 1 or obj.data.library:
                obj.data = obj.data.copy()
            target = obj.data
            if key == "color" and obj.type != "LIGHT":
                _, target = _material(obj)
                if target.is_linked:
                    raise ValueError("Base Color is driven by a node")
                prop, value = "default_value", (*value, target.default_value[3])
            elif key in ("text", "extrusion", "bevel") and obj.type == "FONT":
                prop = {"text": "body", "extrusion": "extrude", "bevel": "bevel_depth"}[key]
            elif key == "lens_mm" and obj.type == "CAMERA":
                prop = "lens"
            elif key in ("energy", "color") and obj.type == "LIGHT":
                prop = key
            else:
                raise ValueError(f"Unsupported {key} for {obj.type}")
        if frame is not None and key == "text":
            raise ValueError("Text is not keyframeable")
        owner = target.id_data
        if frame is None and owner.animation_data and owner.animation_data.action:
            raise ValueError(f"Specify a frame for animated {obj.name}")
        if frame is not None and owner.animation_data and owner.animation_data.action:
            action = owner.animation_data.action
            if action.users > 1:
                owner.animation_data.action = action.copy()
        setattr(target, prop, value)
        if frame is not None:
            if not target.keyframe_insert(data_path=prop, frame=frame):
                raise ValueError(f"Could not keyframe {key}")


def _asset(bpy, asset):
    """Add a local model, pack a texture or set an environment on a private world."""
    path = Path(asset["path"])
    scene = bpy.context.scene
    kind = asset["kind"]
    if kind == "model":
        before = set(bpy.data.objects)
        if path.suffix.lower() == ".blend":
            with bpy.data.libraries.load(str(path), link=False) as (src, dest):
                dest.objects = src.objects
            for obj in dest.objects:
                if obj:
                    scene.collection.objects.link(obj)
        else:
            commands = {
                ".obj": bpy.ops.wm.obj_import,
                ".fbx": bpy.ops.import_scene.fbx,
                ".glb": bpy.ops.import_scene.gltf,
                ".gltf": bpy.ops.import_scene.gltf,
            }
            if "FINISHED" not in commands[path.suffix.lower()](filepath=str(path)):
                raise ValueError("Model import failed")
        added = set(bpy.data.objects) - before
        if not added:
            raise ValueError("No model objects imported")
        return sorted(obj.name for obj in added)
    image = bpy.data.images.load(str(path), check_existing=False)
    image.pack()
    if kind == "texture":
        obj = scene.objects.get(asset["object"])
        if not obj or not obj.data:
            raise ValueError("Unknown texture target")
        if obj.data.users > 1 or obj.data.library:
            obj.data = obj.data.copy()
        mat, socket = _material(obj)
        tree = mat.node_tree
        node = tree.nodes.new("ShaderNodeTexImage")
    else:
        world = scene.world.copy() if scene.world else bpy.data.worlds.new("Environment")
        scene.world = world
        world.use_nodes = True
        tree = world.node_tree
        background = next((n for n in tree.nodes if n.type == "BACKGROUND"), None)
        if not background:
            raise ValueError("Expected a Background node in the world")
        socket = background.inputs["Color"]
        node = tree.nodes.new("ShaderNodeTexEnvironment")
    node.image = image
    tree.links.new(node.outputs["Color"], socket)
    return [image.name]


def _apply(bpy, changes):
    s = bpy.context.scene
    current = s.frame_current
    for change in changes:
        _edit(s, change)
    s.frame_set(current)
    bpy.context.view_layer.update()


def _mute_file_outputs(tree, seen):
    """Keep compositor side outputs out of the render without editing the saved file."""
    if not tree or tree in seen:
        return
    seen.add(tree)
    for node in tree.nodes:
        if node.type == "OUTPUT_FILE":
            node.mute = True
        elif node.type == "GROUP":
            _mute_file_outputs(node.node_tree, seen)


def _render(bpy):
    """Replay a draft with ClipFlow's standard scene script arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("preview", "final"), required=True)
    parser.add_argument("--frames")
    parser.add_argument("--frame", type=int)
    parser.add_argument("--scale-percent", type=int, default=100)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    params = json.loads(args.parameters.read_bytes())
    bpy.ops.wm.open_mainfile(
        filepath=str(Path(__file__).with_name("source.blend")), load_ui=False, use_scripts=False
    )
    _apply(bpy, params.get("changes", []))
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x = r.resolution_x * r.resolution_percentage // 100
    r.resolution_y = r.resolution_y * r.resolution_percentage // 100
    r.resolution_percentage = args.scale_percent
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    r.use_file_extension = True
    frames = args.output / "frames"
    frames.mkdir()
    if args.mode == "final":
        r.filepath = "//frames/frame_######"
        scene.frame_set(1)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.output / "scene.blend"), relative_remap=False)
    _mute_file_outputs(getattr(scene, "compositing_node_group", None), set())
    if args.mode == "preview":
        for i in map(int, args.frames.split(",")) if args.frames else [args.frame]:
            scene.frame_set(i)
            r.filepath = str(frames / f"frame_{i:06d}.png")
            bpy.ops.render.render(write_still=True)
    else:
        bpy.ops.render.render(animation=True)


def main():
    """Keep scene commands separate from user data passed through JSON."""
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1 :]
    if argv[0] != "--inspect-request":
        _render(bpy)
        return
    request = json.loads(Path(argv[1]).read_bytes())
    if Path(bpy.data.filepath).resolve() != Path(request["blend"]).resolve():
        raise ValueError("Unexpected scene loaded")
    added = []
    if "save" in request:
        for asset in request["imports"]:
            added.extend(_asset(bpy, asset))
        _apply(bpy, request["changes"])
        # A copied scene must not resolve original relative links against the draft directory.
        bpy.ops.file.make_paths_absolute()
        bpy.ops.wm.save_as_mainfile(filepath=request["save"], relative_remap=False, copy=True)
    result = _inspect(bpy, request)
    result.update(imported=added[:32], imported_count=len(added))
    Path(argv[2]).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
