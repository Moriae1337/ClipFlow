"""Generate a Fusion composition script for a prepared, trimmed source node."""

from __future__ import annotations

from clipflow.animation.interchange import values
from clipflow.animation.model import Animation
from clipflow.contracts.scalar_curve import ScalarCurve


def _track(name: str, value, frames: int, factor: int = 1) -> str:
    if not isinstance(value, ScalarCurve):
        return f"node.{name} = {factor * value!r}"
    keys = value.keys
    lines = [f"node.{name} = comp:BezierSpline()", "keys = {"]
    for i, k in enumerate(keys):
        parts = [repr(k.value * factor)]
        for delta, field, handle in [(-1, "LH", k.incoming), (1, "RH", k.outgoing)]:
            if 0 <= i + delta < len(keys):
                neighbor = keys[i + delta]
                reach = handle.influence / 100 if handle else 1 / 3
                x = (k.at + reach * (neighbor.at - k.at)) * frames
                y = handle.value if handle else (2 * k.value + neighbor.value) / 3
                parts.append(f"{field} = {{first + {x!r}, {factor * y!r}}}")
        lines.append(f"    [first + {k.at * frames!r}] = {{" + ", ".join(parts) + "},")
    lines += ["}", f"node.{name}:GetConnectedOutput():GetTool():SetKeyFrames(keys, true)"]
    return "\n".join(lines)


def lua(plan: Animation) -> str:
    """Leave existing downstream connections unchanged for review."""
    script = [
        'local comp = assert(comp, "Open the prepared Fusion composition")',
        'local current = assert(comp.ActiveTool, "Select the trimmed source node")',
        "local attrs = comp:GetAttrs()",
        "local first = attrs.COMPN_RenderStart",
        f'assert(attrs.COMPN_RenderEnd - first + 1 == {plan.frames}, "Check composition duration")',
        'local fps = comp:GetPrefs("Comp.FrameFormat.Rate")',
        f'assert(fps and math.abs(fps - {float(plan.rate.fps)!r}) < 0.001, "Check composition rate")',
        'comp:StartUndo("ClipFlow animation")',
        "local ok, err = pcall(function()",
        "local node, keys, black",
    ]
    for e in plan.effects:
        if not e.enabled:
            continue
        p = values(e)
        if e.kind == "opacity":
            script += ['black = comp:AddTool("Background", -32768, -32768)',
                       'black.TopLeftRed = 0', 'black.TopLeftGreen = 0', 'black.TopLeftBlue = 0',
                       'black.TopLeftAlpha = 1', 'node = comp:AddTool("Merge", -32768, -32768)',
                       'node.Background = black.Output', 'node.Foreground = current.Output',
                       _track("Blend", p["value"], plan.frames)]
        elif e.kind == "transform":
            script += ['node = comp:AddTool("Transform", -32768, -32768)', "node.Input = current.Output",
                       _track("Size", p["scale"], plan.frames), _track("Angle", p["rotation_deg"], plan.frames, -1)]
        else:
            raise ValueError(f"No Fusion mapping for {e.kind}.")
        script += [f'node:SetAttrs({{TOOLS_Name="CF_{e.id}"}})', 'current = node']
    script += ["end)", "comp:EndUndo(ok)", "if not ok then error(err) end",
               'print("Review ClipFlow output before connecting to MediaOut")']
    return "\n".join(script) + "\n"
