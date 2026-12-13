"""Preflight portable animation against the actual writers available here."""

from __future__ import annotations

from typing import Literal, Optional

from clipflow.animation.curves import linearize, sample_track
from clipflow.animation.model import CONTROLS, Animation, Effect, scalar
from clipflow.contracts.scalar_curve import ScalarCurve

Target = Literal["preview", "after_effects", "fusion", "capcut", "otio"]
Editor = Literal["after_effects", "fusion", "capcut"]
LUT_KINDS = frozenset({"grade", "look", "hue", "selective", "invert", "flash"})
AE_APPROX = {
    "grade": "Native Exposure and expression-linked channel mixers may clip at different stages.",
    "hue": "Color Balance rotates HLS instead of the preview HSV wheel.",
    "blur": "Native Gaussian Blurriness is estimated as twice the pixel sigma.",
    "sharpen": "Unsharp Mask uses the native kernel and threshold.",
    "bloom": "Glow uses native highlight extraction and falloff. Softness has no separate control.",
    "grain": "Monochrome Noise has a different distribution and seed.",
    "posterize": "Native Posterize uses its own level rounding.",
    "pixelate": "Mosaic uses rounded block counts.",
    "directional_blur": "Native directional kernel and edge handling.",
    "zoom_blur": "CC Radial Fast Blur uses its own radial sampling.",
    "look": "Tint or Tritone interpolates native luma stops.",
    "vignette": "An inverted elliptical mask uses native feather falloff.",
    "rgb_split": "Additive color channels use transparent borders instead of reflected edges.",
}
TARGETS = ("preview", "after_effects", "fusion", "capcut", "otio")
FUSION_CUSTOM = {
    "hue": "HSV rotation assumes normalized SDR RGB. Host playback is unverified.",
    "flash": "Solid RGB mix assumes opaque footage.",
    "invert": "Inverts normalized RGB in the working space.",
    "posterize": "Round-half-up may differ at quantization boundaries.",
    "grade": "Exposure assumes encoded BT.709 RGB. Check project color management.",
    "look": "Luma interpolation assumes encoded BT.709 RGB. Stops are expression constants.",
    "vignette": "Normalized coordinates assume the full image domain.",
}
SUPPORT = {
    "preview": set(CONTROLS),
    "otio": set(CONTROLS),
    "after_effects": {"opacity", "transform", "invert", "flash", *AE_APPROX},
    "fusion": {"opacity", "transform", *FUSION_CUSTOM},
    "capcut": {"opacity", "transform"},
}
NOTES = {
    "preview": "SDR 8-bit MP4, CPU processing and FFmpeg. Editable JSON retained separately.",
    "otio": "Named ClipFlow metadata for round-trip editing. Other hosts may ignore or strip these effects.",
    "after_effects": "JSX creates a new composition. Source must be online. Transform edges use native transparency.",
    "fusion": "Use attach.lua on a clean zero-origin clip or animation.lua for a selected input. Match trim and rate.",
    "capcut": "STDraft placement on one prepared segment. Verify aspect and trim. Alpha reveals underlying tracks. "
              "Linear decoding is simulated. Free desktop import is unverified.",
}


def values(effect: Effect) -> dict:
    return {k: effect.params.get(k, spec.default) for k, spec in CONTROLS[effect.kind].items()}


def capcut_layout(plan: Animation, effect: Effect) -> tuple[dict, dict]:
    """Map normalized canvas coordinates to centered CapCut layout coordinates."""
    p = values(effect)
    if effect.kind == "opacity":
        mapping = {"alpha": (p["value"], 1)}
    else:
        mapping = {"scale_x": (p["scale"], 1), "scale_y": (p["scale"], 1),
                   "rotation": (p["rotation_deg"], 1), "position_x": (p["offset_x"], 2),
                   "position_y": (p["offset_y"], -2)}
    layout = {}
    metrics = {}
    end = effect.end or plan.frames
    windowed = effect.start > 0 or end < plan.frames
    for field, (value, factor) in mapping.items():
        neutral = 1.0 if field in ("alpha", "scale_x", "scale_y") else 0.0
        held = isinstance(value, ScalarCurve) and any(k.hold for k in value.keys)
        if windowed or held or effect.mix != 1:
            if value == neutral and not isinstance(value, ScalarCurve):
                layout[field] = neutral
                continue
            samples = [neutral] * plan.frames
            for i in range(effect.start, end):
                t = (i - effect.start) / (end - effect.start)
                samples[i] = neutral + scalar(effect.mix, t) * (scalar(value, t) - neutral)
            track = sample_track(samples, plan.rate.fps, .01 / abs(factor))
        elif not isinstance(value, ScalarCurve):
            layout[field] = value * factor
            continue
        else:
            track = linearize(value, plan.frames, plan.rate.fps, tolerance=.01 / abs(factor))
        if track.issue:
            raise ValueError(f"{field}: {track.issue} at frame {track.worst_frame}.")
        layout[field + ".keyframes"] = [{"time.ms": t, "value": y * factor} for t, y in track.points]
        metrics[field] = {"keys": len(track.points), "max_linear_error": abs(factor) * track.max_error,
                          "worst_frame": track.worst_frame}
    return layout, metrics


def _problem(plan: Animation, e: Effect, target: Target, seen: set[str]) -> str:
    if e.mask_ref is not None and target != "otio":
        return "Tracked masks require prepared frames in the Python renderer."
    if e.kind not in SUPPORT[target]:
        return "No editable mapping for this operation."
    if target in ("preview", "otio"):
        return ""
    if e.mask and (target != "after_effects" or e.kind in ("opacity", "transform", "vignette")
                   or e.mask.shape == "linear"):
        return "Local mask cannot be transferred by this writer."
    if e.kind == "transform":
        p = values(e)
        if p["anchor_x"] != .5 or p["anchor_y"] != .5:
            return "Only a centered anchor is supported."
    curves = [v for v in [e.mix, *e.params.values()] if isinstance(v, ScalarCurve)]
    if target == "after_effects":
        p = values(e)
        if e.kind == "look" and (e.curves or (e.gradient and len(e.gradient) > 3)):
            return "Tint and Tritone require two or three stops and no custom RGB curve."
        if e.kind == "grain" and (p["size"] != 1 or e.seed is not None):
            return "Native noise cannot preserve custom size or seed."
        if e.kind == "bloom" and (e.tint not in (None, "#FFFFFF") or p["softness"] != .18):
            return "Glow has no direct custom tint or highlight softness mapping."
        if e.kind == "zoom_blur" and (p["center_x"] != .5 or p["center_y"] != .5):
            return "Only the native centered variant is mapped."
        if e.kind == "pixelate" and isinstance(p["size"], ScalarCurve):
            return "Changing pixel size requires nonlinear conversion to Mosaic block counts."
        if e.kind in ("posterize", "grade"):
            bounds = {"posterize": {"levels": 255}, "grade": {"saturation": 2}}
            for name, limit in bounds[e.kind].items():
                v = p[name]
                if any(x > limit for x in ([k.value for k in v.keys] if isinstance(v, ScalarCurve) else [v])):
                    return f"{name} exceeds this native mapping's range of {limit}."
        if e.mask:
            curves.extend(v for v in vars(e.mask).values() if isinstance(v, ScalarCurve))
        if any(h and h.influence < .1 for c in curves for k in c.keys for h in (k.incoming, k.outgoing)):
            return "Temporal influence below the AE 0.1 percent minimum."
        if e.kind == "opacity" and e.mix != 1:
            return "Use opacity.value alone to avoid multiplying two curves."
        return ""
    if target == "fusion" and (e.kind in FUSION_CUSTOM or e.kind == "opacity"):
        if e.kind == "look" and e.curves:
            return "Custom RGB curves require a LUT or pixel export."
        if any(k.hold for c in curves for k in c.keys):
            return "Hold keys for continuous controls require independent testing."
        return ""
    if target == "capcut":
        if e.kind in seen:
            return "Stack would overwrite an existing layout property."
        if e.kind == "transform" and e.mix != 1:
            return "A blend between two images cannot be represented by a single placement."
        return ""
    if e.start or (e.end or plan.frames) != plan.frames:
        return "This writer needs a full-segment interval."
    if e.mix != 1:
        return "Only full mix is supported on this host."
    if any(k.hold for c in curves for k in c.keys):
        return "No verified hold interpolation on this writer."
    return ""


def check_samples(plan: Animation) -> None:
    """Check all active output samples before publishing a portable artifact."""
    for e in plan.effects:
        if not e.enabled:
            continue
        end = e.end or plan.frames
        for frame in range(e.start, end):
            try:
                row = e.sample(frame, plan.frames)
                if e.mask:
                    e.mask.sample(row["progress"], width=1, height=1)
            except ValueError as exc:
                raise ValueError(f"{e.id} at frame {frame}: {exc}") from exc


def preflight(plan: Animation, target: Target) -> dict:
    """Classify every enabled operation and refuse partially editable exports."""
    if target not in SUPPORT:
        raise ValueError("Unknown animation target.")
    rows = []
    seen = set()
    issues = []
    if target == "after_effects" and not 1 <= plan.rate.fps <= 99:
        issues.append("AE composition rate must be within 1–99 fps.")
    for e in plan.effects:
        row = {"id": e.id, "kind": e.kind, "mode": "disabled"}
        rows.append(row)
        if not e.enabled:
            continue
        reason = _problem(plan, e, target, seen)
        seen.add(e.kind)
        if target == "capcut" and not reason:
            try:
                _, row["metrics"] = capcut_layout(plan, e)
            except ValueError as exc:
                reason = str(exc)
        if reason:
            row.update(mode="unsupported", reason=reason)
        elif target == "otio":
            row.update(mode="metadata")
        elif target == "preview":
            row.update(mode="pixels")
        elif target == "capcut" and row["metrics"]:
            row.update(mode="approximate", reason="Millisecond linear keys approximate frame samples. Verify playback.")
        elif target == "fusion" and e.kind in FUSION_CUSTOM:
            row.update(mode="approximate", reason=FUSION_CUSTOM[e.kind] + " Check Custom expressions and interval gates.")
        elif target == "after_effects" and e.kind in AE_APPROX:
            row.update(mode="approximate", reason=AE_APPROX[e.kind])
        elif e.kind == "transform":
            row.update(mode="approximate", reason="Native borders and resampling differ from reflected preview.")
        else:
            row.update(mode="editable")
        if e.mask and not reason and target == "after_effects":
            row.update(mode="approximate", reason=(row.get("reason", "") + " Native mask feather and edges.").strip())
        if target in ("after_effects", "fusion", "capcut"):
            row["editable"] = not bool(reason)
            row["lost_controls"] = _lost_controls(e, target, bool(reason))
    return {"target": target, "supported": not issues and all(r["mode"] != "unsupported" for r in rows),
            "base": "Rendered cut, source edits remain in the referenced EditPlan" if plan.cut else "Video trim",
            "effects": rows, "issues": issues, "notes": NOTES[target], "host_verified": False}


def _lost_controls(effect: Effect, target: Editor, blocked: bool) -> list[str]:
    """Report controls without an independent native counterpart."""
    if blocked:
        options = [k for k in ("mask", "mask_ref", "tint", "seed", "gradient", "curves") if getattr(effect, k) is not None]
        return ["mix", *CONTROLS[effect.kind], *options]
    if target == "capcut":
        return ["mix"] if effect.kind == "opacity" and effect.mix != 1 else []
    if target == "fusion":
        return {"look": ["gradient"], "flash": ["tint"]}.get(effect.kind, [])
    return {"bloom": ["softness", "tint"], "grain": ["size", "seed"],
            "zoom_blur": ["center_x", "center_y"]}.get(effect.kind, [])


def compatibility() -> dict:
    """Classify neutral full-clip defaults independently of installed hosts."""
    rows = {}
    for kind in CONTROLS:
        plan = Animation(video="sample.mp4", frames=30, effects=[{"id": "sample", "kind": kind}])
        rows[kind] = {target: preflight(plan, target)["effects"][0]["mode"]
                      for target in ("after_effects", "fusion", "capcut")}
    return rows


def lut_option(plan: Animation) -> dict:
    """Allow one RGB lookup only when the entire active stack is pointwise and constant."""
    active = [e for e in plan.effects if e.enabled]
    blocked = [e.id for e in active if e.kind not in LUT_KINDS or e.start or e.mask or e.mask_ref
               or (e.end or plan.frames) != plan.frames
               or any(isinstance(v, ScalarCurve) for v in (e.mix, *e.params.values()))]
    return {"supported": bool(active) and not blocked, "blocked_ids": blocked,
            "note": "33³ encoded BT.709 RGB approximation. One combined LUT, no individual native controls. "
                    "Sharp hue selections can diverge. Verify LUT import and availability on your host."}


def prefix_option(plan: Animation, target: Editor, allow_approximation: bool) -> Optional[dict]:
    """Find the shortest rendered prefix that leaves a usable native suffix."""
    if target not in ("after_effects", "fusion", "capcut"):
        raise ValueError("Expected an editable host.")
    remaining = []
    occupied = set()
    for i in reversed(range(len(plan.effects))):
        effect = plan.effects[i]
        if not effect.enabled:
            continue
        # CapCut has one layout per segment. Give the last occurrence priority.
        conflict = target == "capcut" and effect.kind in occupied
        report = preflight(plan.model_copy(update={"effects": (effect,)}), target)
        if report["issues"]:
            return None
        approximate = any(row["mode"] == "approximate" for row in report["effects"])
        if conflict or not report["supported"] or (approximate and not allow_approximation):
            if not remaining:
                return None
            return {"through_id": effect.id, "rendered": [e.id for e in plan.effects[:i + 1] if e.enabled],
                    "editable": remaining[::-1], "allow_approximation": allow_approximation,
                    "warning": "New SDR ProRes base over black, no alpha. Relink the prepared segment to this file."}
        remaining.append(effect.id)
        occupied.add(effect.kind)
    return None
