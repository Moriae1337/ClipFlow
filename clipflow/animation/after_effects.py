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
        mask = None
        if e.mask:
            mask = {"shape": e.mask.shape, "invert": e.mask.invert}
            for key in ("center_x", "center_y", "width", "height", "angle_deg", "feather"):
                mask[key] = _track(getattr(e.mask, key), start, end - start)
        layers.append({"id": e.id, "kind": e.kind, "start": start, "end": end, "tracks": tracks,
                       "mix": _track(e.mix, start, end - start), "color": tint, "stops": stops, "mask": mask})
    return {"file": str(source), "fps": fps, "duration": plan.frames / fps,
            "trim": plan.source_start, "layers": layers}


def jsx(plan: Animation, source: Path, *, relative: bool = False) -> str:
    """Create a new comp per operation to preserve stack order and original footage."""
    data = json.dumps(payload(plan, source), ensure_ascii=True, allow_nan=False)
    script = _SCRIPT
    if relative:
        if source.is_absolute() or source.name != str(source):
            raise ValueError("A packaged source must be next to the script.")
        script = script.replace("new File(p.file)", 'new File(new File($.fileName).parent.fsName + "/" + p.file)')
    return script.replace("/*DATA*/", data)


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
    function slider(layer, name, track, scale) {
        var s = layer.property("ADBE Effect Parade").addProperty("ADBE Slider Control");
        s.name = "CF " + name;
        apply(s.property(1), track, scale, 0);
    }
    function link(property, formula) {
        property.expression = formula;
        if (property.expressionError) { throw Error(property.expressionError); }
    }
    function localMask(layer, m) {
        slider(layer, "Mask X", m.center_x, w);
        slider(layer, "Mask Y", m.center_y, h);
        slider(layer, "Width", m.width, w);
        slider(layer, "Height", m.height, h);
        slider(layer, "Rotation", m.angle_deg, 1);
        slider(layer, "Edge", m.feather, Math.min(w,h));
        var mask = layer.property("ADBE Mask Parade").addProperty("ADBE Mask Atom");
        mask.inverted = m.invert;
        var formula =
             'var a=effect("CF Width")(1)/2,b=effect("CF Height")(1)/2;'+
             'var x=effect("CF Mask X")(1),y=effect("CF Mask Y")(1);'+
             'var r=degreesToRadians(effect("CF Rotation")(1)),c=Math.cos(r),s=Math.sin(r);'+
             'function v(i,j){return [c*i-s*j,s*i+c*j];}'+
             'function pt(i,j){var q=v(i,j);return [x+q[0],y+q[1]];}';
        if (m.shape === "ellipse") {
            formula += 'var u=a*.55228475,z=b*.55228475;'+
                'createPath([pt(a,0),pt(0,b),pt(-a,0),pt(0,-b)],'+
                '[v(0,-z),v(u,0),v(0,z),v(-u,0)],[v(0,z),v(-u,0),v(0,-z),v(u,0)],true)';
        } else {
            formula += 'createPath([pt(-a,-b),pt(a,-b),pt(a,b),pt(-a,b)],[],[],true)';
        }
        link(mask.property("ADBE Mask Shape"), formula);
        link(mask.property("ADBE Mask Feather"), 'var f=effect("CF Edge")(1);[f,f]');
    }
    function splitChannels(prev, a) {
        var separated = makeComp("RGB " + a.id);
        for (var n=0;n<3;n++) {
            var part = separated.layers.add(prev);
            if (part.hasAudio) { part.audioEnabled = false; }
            part.name = ["Red","Green","Blue"][n];
            var fx = part.property("ADBE Effect Parade").addProperty("ADBE CHANNEL MIXER");
            for (var j=0;j<3;j++) { if (n!==j) fx.property(5*j+1).setValue(0); }
            part.blendingMode = BlendingMode.ADD;
            if (n!==1) {
                var pos = part.property("ADBE Transform Group").property("ADBE Position");
                pos.dimensionsSeparated = true;
                apply(pos.getSeparationFollower(0), a.tracks.offset_x, (1-n)*w, w/2);
                apply(pos.getSeparationFollower(1), a.tracks.offset_y, (1-n)*h, h/2);
            }
        }
        return separated;
    }
    function vignette(layer, t) {
        slider(layer, "Intensity", t.intensity, 100);
        slider(layer, "Radius", t.radius, 100);
        slider(layer, "Feather", t.feather, 100);
        slider(layer, "Center X", t.center_x, w);
        slider(layer, "Center Y", t.center_y, h);
        link(layer.property("ADBE Transform Group").property("ADBE Opacity"),
             'value*effect("CF Intensity")(1)/100');
        var mask = layer.property("ADBE Mask Parade").addProperty("ADBE Mask Atom");
        mask.inverted = true;
        link(mask.property("ADBE Mask Shape"),
             'var r=(effect("CF Radius")(1)+effect("CF Feather")(1)/2)/200;'+
             'var a=width*r,b=height*r,x=effect("CF Center X")(1),y=effect("CF Center Y")(1);'+
             'var u=a*.55228475,v=b*.55228475;'+
             'createPath([[x+a,y],[x,y+b],[x-a,y],[x,y-b]],'+
             '[[0,-v],[u,0],[0,v],[-u,0]],[[0,v],[-u,0],[0,-v],[u,0]],true)');
        link(mask.property("ADBE Mask Feather"),
             'var f=effect("CF Feather")(1)/200; [width*f,height*f]');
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
        case "opacity": case "flash": case "transform": case "rgb_split": return;
        case "invert": add("ADBE Invert"); return;
        case "grade":
            slider(top, "Contrast", t.contrast, 100);
            slider(top, "Saturation", t.saturation, 100);
            add("ADBE Exposure2");
            apply(prop("0003"), t.exposure, 1, 0);
            add("ADBE CHANNEL MIXER");
            fx.name = "Contrast around mid-gray";
            var row, col, weights = [0.2126, 0.7152, 0.0722];
            for (row=0; row<3; row++) {
                link(fx.property(5*row+1), 'effect("CF Contrast")(1)');
                link(fx.property(4*row+4), '(100-effect("CF Contrast")(1))/2');
            }
            add("ADBE CHANNEL MIXER");
            fx.name = "BT.709 Saturation";
            for (row=0; row<3; row++) {
                for (col=0; col<3; col++) {
                    link(fx.property(4*row+col+1),
                         'var s=effect("CF Saturation")(1);(100-s)*'+weights[col]+(row===col?'+s':''));
                }
            }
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
            vignette(top, t);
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
            if (a.kind === "flash" || a.kind === "vignette") {
                top = comp.layers.addSolid(a.kind === "flash" ? a.color : [0,0,0], a.id, w, h, 1, p.duration);
            } else {
                if (a.kind === "opacity") {
                    var matte = comp.layers.addSolid([0,0,0], "Black", w, h, 1, p.duration);
                    matte.inPoint = a.start; matte.outPoint = a.end;
                }
                top = comp.layers.add(a.kind === "rgb_split" ? splitChannels(prev, a) : prev);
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
            if (a.mask) { localMask(top, a.mask); }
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
