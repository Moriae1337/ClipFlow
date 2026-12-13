"""Write editable composition placements without rendering pixels."""

from __future__ import annotations

import json
from pathlib import Path

from clipflow.animation.otio import _item
from clipflow.contracts.composition import Composition
from clipflow.contracts.scalar_curve import ScalarCurve


def placement_transform(layer):
    """Select a single centered transform whose outside pixels are transparent."""
    ops = layer.effects.effects
    if len(ops) == 1 and ops[0].kind == "motion_tile" and ops[0].mode == "transparent":
        transform = ops[0].transform
        if transform.anchor_x == transform.anchor_y == 0.5:
            return transform
    return None


def issues(plan: Composition, target: str) -> list[str]:
    """List controls that require a different adapter or explicit flattening."""
    errors = []
    for layer in plan.walk():

        def reject(condition, label, name=layer.id):
            if condition:
                errors.append(f"{name}: {label}")

        reject(layer.adjustment, "adjustment")
        reject(layer.children and target not in ("after_effects", "otio"), "nested composition")
        reject(layer.mask or layer.include_mask or layer.exclude_mask, "registry masks")
        reject(layer.track_matte or layer.matte_only, "track matte")
        reject(layer.despill, "despill")
        reject(layer.speed != 1 or layer.reverse or layer.loop, "source retiming")
        reject(layer.blend_mode != "normal", "blend mode")
        reject(not layer.enabled and target == "capcut", "disabled layer")
        reject(layer.effects.motion_blur.samples > 1, "motion blur")
        reject(
            isinstance(layer.opacity.value, ScalarCurve) and target not in ("after_effects", "otio"),
            "animated opacity",
        )
        reject(target == "otio" and layer.opacity.value != 1, "opacity")
        transform = placement_transform(layer)
        if transform and target != "otio":
            if target != "after_effects":
                reject(
                    any(
                        isinstance(v, ScalarCurve)
                        for v in (
                            transform.offset_x,
                            transform.offset_y,
                            transform.scale,
                            transform.rotation_deg,
                        )
                    ),
                    "animated transform",
                )
        else:
            for op in layer.effects.effects:
                reject(True, op.kind)
    return errors


def otio(plan: Composition, files: dict[str, Path], audio: bool) -> dict:
    """Keep one video track per placement and embed the complete neutral recipe."""
    rate = float(plan.fps)

    def span(start, length):
        def time(value):
            return {"OTIO_SCHEMA": "RationalTime.1", "rate": rate, "value": value}

        return {"OTIO_SCHEMA": "TimeRange.1", "start_time": time(start), "duration": time(length)}

    def gap(length):
        return _item("Gap.1", "gap", source_range=span(0, length))

    def track(layer, sound=False):
        if layer.children:
            item = _item(
                "Stack.1",
                layer.id,
                children=[track(x) for x in layer.children],
                source_range=span(layer.start_frame, layer.duration_frames),
            )
        elif layer.adjustment:
            item = gap(layer.duration_frames)
        else:
            media = {
                "OTIO_SCHEMA": "ExternalReference.1",
                "target_url": files[layer.id].as_uri(),
                "available_range": None,
                "available_image_bounds": None,
                "name": "",
                "metadata": {},
            }
            item = _item(
                "Clip.2",
                layer.id,
                active_media_reference_key="DEFAULT_MEDIA",
                media_references={"DEFAULT_MEDIA": media},
                source_range=span(layer.source_start_seconds * rate, layer.duration_frames),
            )
        item["enabled"] = layer.enabled
        item["metadata"] = {"ClipFlow": layer.model_dump(mode="json", exclude={"children"})}
        children = [gap(layer.start_frame)] if layer.start_frame else []
        children.append(item)
        remainder = plan.duration_frames - layer.start_frame - layer.duration_frames
        if remainder:
            children.append(gap(remainder))
        return _item("Track.1", layer.id, kind="Audio" if sound else "Video", children=children)

    tracks = [track(layer) for layer in plan.layers]
    if audio:
        tracks.append(track(plan.layers[0], True))
    return {
        "OTIO_SCHEMA": "Timeline.1",
        "name": plan.id,
        "global_start_time": None,
        "metadata": {"ClipFlow": plan.model_dump(mode="json")},
        "tracks": _item("Stack.1", "ClipFlow", children=tracks),
    }


def jsx(plan: Composition, files: dict[str, Path]) -> str:
    """Build editable AE comps with sampled opacity and explicit source in-points."""
    fps = float(plan.fps)

    def placement(layer):
        value = layer.opacity.value
        alpha = (
            [100 * layer.opacity.sample(i / layer.duration_frames) for i in range(layer.duration_frames)]
            if isinstance(value, ScalarCurve)
            else value * 100
        )
        transform = placement_transform(layer)
        keys = []
        if transform:
            animated = any(
                isinstance(v, ScalarCurve)
                for v in (transform.offset_x, transform.offset_y, transform.scale, transform.rotation_deg)
            )
            for i in range(layer.duration_frames if animated else 1):
                pose = transform.sample(i / layer.duration_frames, width=plan.width, height=plan.height)
                keys.append([pose.offset_x_px, pose.offset_y_px, pose.scale, pose.rotation_deg])
        return dict(
            name=layer.id,
            keys=keys,
            enabled=layer.enabled,
            start=layer.start_frame / fps,
            end=(layer.start_frame + layer.duration_frames) / fps,
            trim=layer.source_start_seconds,
            alpha=alpha,
            children=[placement(x) for x in layer.children],
            path=None if layer.children else str(files[layer.id]),
            audio=layer.id == "base",
        )

    data = dict(
        width=plan.width,
        height=plan.height,
        fps=fps,
        duration=plan.duration_frames / fps,
        items=[placement(layer) for layer in plan.layers],
    )
    return (
        r"""(function(p) {
    if (!app.project) app.newProject();
    function build(name,items) {
        var comp=app.project.items.addComp(name,p.width,p.height,1,p.duration,p.fps);
        for (var i=0;i<items.length;i++) {
            var a=items[i], src, file;
            if (a.children.length) src=build(a.name,a.children);
            else {
                file=new File(a.path);
                if (!file.exists) throw Error("Missing source: "+a.name);
                var options=new ImportOptions(file); options.sequence=false;
                src=app.project.importFile(options);
            }
            var l=comp.layers.add(src);
            l.name=a.name; l.enabled=a.enabled;
            if (l.hasAudio) l.audioEnabled=a.audio;
            l.startTime=a.children.length ? 0 : a.start-a.trim;
            l.inPoint=a.start; l.outPoint=a.end;
            var t=l.property("ADBE Transform Group");
            var scale=100*Math.min(p.width/src.width,p.height/src.height);
            if (a.path && /\.png$/i.test(a.path)) scale=Math.min(scale,100);
            t.property("ADBE Scale").setValue([scale,scale]);
            t.property("ADBE Position").setValue([p.width/2,p.height/2]);
            for (var k=0;k<a.keys.length;k++) {
                var q=a.keys[k], time=a.start+k/p.fps;
                t.property("ADBE Position").setValueAtTime(time,[p.width/2+q[0],p.height/2+q[1]]);
                t.property("ADBE Scale").setValueAtTime(time,[scale*q[2],scale*q[2]]);
                t.property("ADBE Rotate Z").setValueAtTime(time,q[3]);
            }
            var opacity=t.property("ADBE Opacity");
            if (typeof a.alpha=="number") opacity.setValue(a.alpha);
            else for(var j=0;j<a.alpha.length;j++) opacity.setValueAtTime(a.start+j/p.fps,a.alpha[j]);
        }
        return comp;
    }
    app.beginUndoGroup("ClipFlow layers");
    try {build("ClipFlow",p.items).openInViewer();} finally {app.endUndoGroup();}
})("""
        + json.dumps(data, ensure_ascii=True, allow_nan=False)
        + ");"
    )


def fusion(plan: Composition) -> str:
    """Merge user-prepared timeline-aligned sources without replacing MediaOut."""
    lines = [
        'local c=assert(comp,"Open a Fusion composition")',
        "local a=c:GetAttrs()",
        "local first=a.COMPN_RenderStart",
        f'assert(a.COMPN_RenderEnd-first+1=={plan.duration_frames},"Check duration")',
        f'assert(math.abs(c:GetPrefs("Comp.FrameFormat.Rate")-{float(plan.fps)})<0.001,"Check FPS")',
        'local current=assert(c:FindTool("CF_Input_0"),"Prepare CF_Input_0")',
    ]
    for i in range(1, len(plan.layers)):
        lines.append(f'local src{i}=assert(c:FindTool("CF_Input_{i}"),"Prepare CF_Input_{i}")')
    lines += ['c:StartUndo("ClipFlow layers")', "local ok,err=pcall(function()", "local m"]
    for i, layer in enumerate(plan.layers[1:], 1):
        start = layer.start_frame
        end = start + layer.duration_frames
        opacity = layer.opacity.value if layer.enabled else 0
        transform = placement_transform(layer)
        if transform:
            lines.extend(
                [
                    'm=c:AddTool("Transform",-32768,-32768)',
                    f"m.Input=src{i}.Output",
                    f"m.Size={transform.scale}",
                    f"m.Angle={-transform.rotation_deg}",
                    f"m.Center={{{0.5 + transform.offset_x},{0.5 - transform.offset_y}}}",
                    f"src{i}=m",
                ]
            )
        lines.extend(
            [
                'm=c:AddTool("Merge",-32768,-32768)',
                "m.Background=current.Output",
                f"m.Foreground=src{i}.Output",
                f'm:SetAttrs({{TOOLS_Name="CF_Merge_{i}"}})',
                f'm.Blend:SetExpression("iif(time >= "..(first+{start}).." and time < "..(first+{end})..", {opacity}, 0)")',
                "current=m",
            ]
        )
    return (
        "\n".join(
            lines
            + [
                "end)",
                "c:EndUndo(ok)",
                "if not ok then error(err) end",
                'print("Review output before connecting to MediaOut")',
            ]
        )
        + "\n"
    )
