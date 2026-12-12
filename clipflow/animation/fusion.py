"""Generate a Fusion composition script for a prepared, trimmed source node."""

from __future__ import annotations

from clipflow.animation.interchange import values
from clipflow.animation.model import Animation
from clipflow.contracts.scalar_curve import ScalarCurve


def _spline(value: ScalarCurve, frames: int, factor: int, offset: float, origin: str) -> str:
    keys = value.keys
    lines = ["{"]
    for i, k in enumerate(keys):
        parts = [repr(k.value * factor + offset)]
        for delta, field, handle in [(-1, "LH", k.incoming), (1, "RH", k.outgoing)]:
            if 0 <= i + delta < len(keys):
                neighbor = keys[i + delta]
                reach = handle.influence / 100 if handle else 1 / 3
                x = (k.at + reach * (neighbor.at - k.at)) * frames
                y = handle.value if handle else (2 * k.value + neighbor.value) / 3
                parts.append(f"{field} = {{{origin}{x!r}, {factor * y + offset!r}}}")
        lines.append(f"    [{origin}{k.at * frames!r}] = {{" + ", ".join(parts) + "},")
    lines.append("}")
    return "\n".join(lines)


def _track(name: str, value, frames: int, factor: int = 1, offset: float = 0) -> str:
    if not isinstance(value, ScalarCurve):
        return f"{name} = {factor * value + offset!r}"
    spline = _spline(value, frames, factor, offset, "first + ")
    return (f"{name} = comp:BezierSpline()\nkeys = {spline}\n"
            f"{name}:GetConnectedOutput():GetTool():SetKeyFrames(keys, true)")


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
        "local node, keys, black, path",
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
                       _track("node.Blend", p["value"], plan.frames)]
        elif e.kind == "transform":
            script += ['node = comp:AddTool("Transform", -32768, -32768)', "node.Input = current.Output",
                       _track("node.Size", p["scale"], plan.frames),
                       _track("node.Angle", p["rotation_deg"], plan.frames, -1)]
            if p["offset_x"] != 0 or p["offset_y"] != 0:
                script += ["node.Center = comp:XYPath()", "path = node.Center:GetConnectedOutput():GetTool()",
                           _track("path.X", p["offset_x"], plan.frames, 1, .5),
                           _track("path.Y", p["offset_y"], plan.frames, -1, .5)]
        else:
            raise ValueError(f"No Fusion mapping for {e.kind}.")
        script += [f'node:SetAttrs({{TOOLS_Name="CF_{e.id}"}})', 'current = node']
    script += ["end)", "comp:EndUndo(ok)", "if not ok then error(err) end",
               'print("Review ClipFlow output before connecting to MediaOut")']
    return "\n".join(script) + "\n"


def setting(plan: Animation) -> str:
    """Build a zero-origin Fusion group with editable scalar spline modifiers."""
    tools = ['CFInput = Transform { Inputs = {}, ViewInfo = OperatorInfo { Pos = {0,0} } }']
    previous = "CFInput"
    for i, e in enumerate(plan.effects, 1):
        if not e.enabled:
            continue
        name = f"CF{i}_{e.id.replace('-', '_')}"
        p = values(e)

        def control(field, value, factor=1, offset=0, *, prefix=name):
            if not isinstance(value, ScalarCurve):
                return f"{field} = Input {{ Value = {factor * value + offset!r} }}"
            spline = prefix + "_" + field
            keys = _spline(value, plan.frames, factor, offset, "")
            tools.append(f"{spline} = BezierSpline {{ KeyFrames = {keys} }}")
            return f'{field} = Input {{ SourceOp = "{spline}", Source = "Value" }}'

        x = i * 130
        if e.kind == "opacity":
            background = name + "_Black"
            tools.append(f"{background} = Background {{ Inputs = {{ TopLeftAlpha = Input {{ Value = 1 }} }}, "
                         f"ViewInfo = OperatorInfo {{ Pos = {{{x}, -50}} }} }}")
            op = "Merge"
            inputs = [f'Background = Input {{ SourceOp = "{background}", Source = "Output" }}',
                      f'Foreground = Input {{ SourceOp = "{previous}", Source = "Output" }}',
                      control("Blend", p["value"])]
        elif e.kind == "transform":
            op = "Transform"
            inputs = [f'Input = Input {{ SourceOp = "{previous}", Source = "Output" }}',
                      control("Size", p["scale"]), control("Angle", p["rotation_deg"], -1)]
            if p["offset_x"] != 0 or p["offset_y"] != 0:
                axes = [control("X", p["offset_x"], 1, .5), control("Y", p["offset_y"], -1, .5)]
                tools.append(name + "_XY = XYPath { Inputs = { " + ", ".join(axes) + " } }")
                inputs.append(f'Center = Input {{ SourceOp = "{name}_XY", Source = "Value" }}')
        else:
            raise ValueError(f"No Fusion mapping for {e.kind}.")
        tools.append(f"{name} = {op} {{ Inputs = {{ " + ", ".join(inputs) +
                     f" }}, ViewInfo = OperatorInfo {{ Pos = {{{x},0}} }} }}")
        previous = name
    return ('{ Tools = ordered() { ClipFlow = GroupOperator {\n'
            'Inputs = ordered() { MainInput1 = InstanceInput { SourceOp = "CFInput", Source = "Input" } },\n'
            'Outputs = { MainOutput1 = InstanceOutput { SourceOp = "' + previous + '", Source = "Output" } },\n'
            'Tools = ordered() {\n' + ',\n'.join(tools) + '\n} } }, ActiveTool = "ClipFlow" }\n')
