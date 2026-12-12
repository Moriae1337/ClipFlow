"""Compile animation into a standalone, non-destructive After Effects JSX import."""

from __future__ import annotations

import json
from pathlib import Path

from clipflow.animation.interchange import values
from clipflow.animation.model import DEFAULT_GRADIENT, Animation
from clipflow.contracts.scalar_curve import ScalarCurve


def _track(value, start: float, length: float) -> dict:
    """Convert absolute handle coordinates to signed speed per second."""
    if not isinstance(value, ScalarCurve):
        return {"constant": value}
    keys = value.keys
    points = [{"t": start + k.at * length, "v": k.value} for k in keys]
    for i, (a, b) in enumerate(zip(keys, keys[1:])):
        left, right = points[i:i+2]
        dt = (b.at - a.at) * length
        slope = (b.value - a.value) / dt
        if a.hold:
            left["outType"] = "HOLD"
            right["inType"] = "HOLD"
        elif a.outgoing or b.incoming:
            left["outType"] = right["inType"] = "BEZIER"
            x, y = a.outgoing, b.incoming
            left["outEase"] = ([(x.value - a.value) * 100 / (dt * x.influence), x.influence]
                               if x else [slope, 100 / 3])
            right["inEase"] = ([(b.value - y.value) * 100 / (dt * y.influence), y.influence]
                               if y else [slope, 100 / 3])
    return {"points": points}


def payload(plan: Animation, source: Path) -> dict:
    fps = float(plan.rate.fps)
    layers = []
    for e in plan.effects:
        if not e.enabled:
            continue
        start = e.start / fps
        end = (e.end or plan.frames) / fps
        tracks = {k: _track(v, start, end - start) for k, v in values(e).items()}
        tint = [v / 255 for v in bytes.fromhex((e.tint or "#FFFFFF")[1:])]
        stops = [[v / 255 for v in bytes.fromhex(c[1:])] + [1] for c in (e.gradient or DEFAULT_GRADIENT)]
        layers.append({"id": e.id, "kind": e.kind, "start": start, "end": end, "tracks": tracks,
                       "mix": _track(e.mix, start, end - start), "color": tint, "stops": stops})
    return {"file": str(source), "fps": fps, "duration": plan.frames / fps,
            "trim": plan.source_start, "layers": layers}


def jsx(plan: Animation, source: Path) -> str:
    """Create a new comp per operation to preserve stack order and original footage."""
    data = json.dumps(payload(plan, source), ensure_ascii=True, allow_nan=False)
    return _SCRIPT.replace("/*DATA*/", data)


_SCRIPT = r"""(function (p) {
    function apply(prop, track, scale, offset, size) {
        function value(v) {
            var y = offset + scale * v;
            return size === 2 ? [y, y] : y;
        }
        function ease(a) {
            var v = a || [0, 33.333333];
            var e = new KeyframeEase(v[0] * scale, v[1]);
            return size === 2 ? [e, e] : [e];
        }
        if (!track.points) { prop.setValue(value(track.constant)); return; }
        if (!prop.canVaryOverTime) { throw Error("Property is not animatable"); }
        var i, k, times = [], vals = [];
        for (i = 0; i < track.points.length; i++) {
            k = track.points[i]; times.push(k.t); vals.push(value(k.v));
        }
        prop.setValuesAtTimes(times, vals);
        if (prop.numKeys !== times.length) { throw Error("Key count mismatch"); }
        for (i = 0; i < times.length; i++) {
            k = track.points[i];
            if (k.inEase || k.outEase) {
                prop.setTemporalEaseAtKey(i+1, ease(k.inEase), ease(k.outEase));
            }
            prop.setInterpolationTypeAtKey(i+1, KeyframeInterpolationType[k.inType || "LINEAR"],
                                               KeyframeInterpolationType[k.outType || "LINEAR"]);
        }
    }
    function pair(prop, x, y, w, h, centered) {
        prop.dimensionsSeparated = true;
        apply(prop.getSeparationFollower(0), x, w, centered ? w/2 : 0);
        apply(prop.getSeparationFollower(1), y, h, centered ? h/2 : 0);
    }
    function makeComp(name) {
        return app.project.items.addComp(name, w, h, 1, p.duration, p.fps);
    }
    function controls(top, a) {
        var t = a.tracks, side = Math.min(w, h), fx, palette = a.stops;
        function add(match) {
            fx = top.property("ADBE Effect Parade").addProperty(match);
            if (!fx) { throw Error("Unavailable effect " + match); }
        }
        function prop(id) {
            var control = fx.property(fx.matchName + "-" + id);
            if (!control) { throw Error("Missing native control " + fx.matchName + " " + id); }
            return control;
        }
        switch (a.kind) {
        case "opacity": case "flash": case "transform": return;
        case "invert": add("ADBE Invert"); return;
        case "grade":
            add("ADBE Lumetri");
            apply(prop("0011"), t.exposure, 1, 0);
            apply(prop("0012"), t.contrast, 100, -100);
            apply(prop("0020"), t.saturation, 100, 0);
            return;
        case "hue":
            add("ADBE Color Balance (HLS)");
            apply(prop("0001"), t.degrees, 1, 0);
            return;
        case "blur":
            add("ADBE Gaussian Blur 2");
            apply(prop("0001"), t.sigma, side * 2, 0);
            return;
        case "sharpen":
            add("ADBE Unsharp Mask2");
            apply(prop("0001"), t.amount, 100, 0);
            apply(prop("0002"), t.radius, side, 0);
            return;
        case "bloom":
            add("ADBE Glo2");
            apply(prop("0002"), t.threshold, 255, 0);
            apply(prop("0003"), t.radius, side, 0);
            apply(prop("0004"), t.intensity, 1, 0);
            return;
        case "grain":
            add("ADBE Noise2");
            apply(prop("0001"), t.amount, 100, 0);
            prop("0002").setValue(0);
            return;
        case "posterize":
            add("ADBE Posterize");
            apply(prop("0001"), t.levels, 1, 0);
            return;
        case "pixelate":
            add("ADBE Mosaic");
            prop("0001").setValue(Math.max(1, Math.round(w/t.size.constant)));
            prop("0002").setValue(Math.max(1, Math.round(h/t.size.constant)));
            return;
        case "directional_blur":
            add("ADBE Motion Blur");
            apply(prop("0001"), t.angle_deg, 1, 90);
            apply(prop("0002"), t.length, side, 0);
            return;
        case "zoom_blur":
            add("CC Radial Fast Blur");
            apply(prop("0002"), t.amount, 100, 0);
            return;
        case "look":
            if (palette.length === 2) {
                add("ADBE Tint");
                prop("0001").setValue(palette[0]); prop("0002").setValue(palette[1]);
                apply(prop("0003"), t.gradient_mix, 100, 0);
            } else {
                add("ADBE Tritone");
                prop("0001").setValue(palette[2]); prop("0002").setValue(palette[1]);
                prop("0003").setValue(palette[0]);
                apply(prop("0004"), t.gradient_mix, -100, 100);
            }
            return;
        case "vignette":
            add("ADBE Lumetri");
            apply(prop("0051"), t.intensity, -3, 0);
            apply(prop("0052"), t.radius, 100, 0);
            apply(prop("0054"), t.feather, 100, 0);
            return;
        default: throw Error("No control mapping " + a.kind);
        }
    }
    var file = new File(p.file);
    if (!file.exists) { throw Error("ClipFlow source is offline"); }
    if (!app.project) { app.newProject(); }
    app.beginUndoGroup("ClipFlow editable animation");
    try {
        var source = app.project.importFile(new ImportOptions(file));
        var w = source.width, h = source.height;
        if (Math.abs(source.pixelAspect - 1) > 0.0001 || source.duration + 0.0001 < p.trim + p.duration) {
            throw Error("Check source duration and pixel aspect");
        }
        var comp = makeComp("ClipFlow source"), base = comp.layers.add(source);
        base.startTime = -p.trim; base.inPoint = 0; base.outPoint = p.duration;
        for (var i = 0; i < p.layers.length; i++) {
            var a = p.layers[i], prev = comp, t = a.tracks, top;
            comp = makeComp("ClipFlow " + a.id);
            comp.layers.add(prev);
            if (a.kind === "flash") {
                top = comp.layers.addSolid(a.color, a.id, w, h, 1, p.duration);
            } else {
                if (a.kind === "opacity") {
                    var matte = comp.layers.addSolid([0,0,0], "Black", w, h, 1, p.duration);
                    matte.inPoint = a.start; matte.outPoint = a.end;
                }
                top = comp.layers.add(prev);
                if (top.hasAudio) { top.audioEnabled = false; }
            }
            top.name = a.id;
            top.inPoint = a.start; top.outPoint = a.end;
            var tr = top.property("ADBE Transform Group");
            if (a.kind === "opacity") {
                apply(tr.property("ADBE Opacity"), t.value, 100, 0);
            } else {
                apply(tr.property("ADBE Opacity"), a.mix, 100, 0);
            }
            controls(top, a);
            if (a.kind === "transform") {
                if (t.anchor_x.constant !== 0.5 || t.anchor_y.constant !== 0.5) {
                    throw Error("Only the center anchor is supported");
                }
                pair(tr.property("ADBE Position"), t.offset_x, t.offset_y, w, h, true);
                apply(tr.property("ADBE Scale"), t.scale, 100, 0, 2);
                apply(tr.property("ADBE Rotate Z"), t.rotation_deg, 1, 0);
            }
        }
        comp.openInViewer();
    } finally { app.endUndoGroup(); }
})(/*DATA*/);
"""
