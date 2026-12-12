"""Generate a Fusion composition script for a prepared, trimmed source node."""

from __future__ import annotations

from clipflow.animation.interchange import FUSION_CUSTOM, values
from clipflow.animation.model import DEFAULT_GRADIENT, Animation, Effect
from clipflow.contracts.scalar_curve import ScalarCurve


def _spline(value: ScalarCurve, frames: int, factor: int, offset: float, origin: str, start: int = 0) -> str:
    keys = value.keys
    lines = ["{"]
    for i, k in enumerate(keys):
        parts = [repr(k.value * factor + offset)]
        for delta, field, handle in [(-1, "LH", k.incoming), (1, "RH", k.outgoing)]:
            if 0 <= i + delta < len(keys):
                neighbor = keys[i + delta]
                reach = handle.influence / 100 if handle else 1 / 3
                x = start + (k.at + reach * (neighbor.at - k.at)) * frames
                y = handle.value if handle else (2 * k.value + neighbor.value) / 3
                parts.append(f"{field} = {{{origin}{x!r}, {factor * y + offset!r}}}")
        lines.append(f"    [{origin}{start + k.at * frames!r}] = {{" + ", ".join(parts) + "},")
    lines.append("}")
    return "\n".join(lines)


def _exposure(channel: str) -> str:
    """Apply EV in linear light and contrast around encoded mid-gray."""
    linear = f"if({channel}<0.081,{channel}/4.5,(({channel}+0.099)/1.099)^(1/0.45))"
    scaled = f"({linear}*2^n2)"
    encoded = f"if({scaled}<0.018,4.5*{scaled},1.099*{scaled}^0.45-0.099)"
    return f"(if(abs(n2)>0,{encoded},{channel})-0.5)*n3+0.5"


def _custom(effect: Effect) -> tuple[dict, dict]:
    """Compile only built-in expressions, with numeric inputs in catalog order."""
    color = bytes.fromhex((effect.tint or "#FFFFFF")[1:])
    result = {"AlphaExpression": "a1"}
    numbers = {"Strength": effect.mix, **values(effect)}
    kind = effect.kind
    if kind == "grade":
        for i, channel in enumerate(("r1", "g1", "b1"), 1):
            result[f"Intermediate{i}"] = _exposure(channel)
    elif kind == "vignette":
        result["Intermediate1"] = "min(1,max(0,(2*sqrt((x-n2)^2+(1-y-n3)^2)-n5)/n6))"
    elif kind == "look":
        result["Intermediate1"] = "0.2126*r1+0.7152*g1+0.0722*b1"
        stops = [bytes.fromhex(s[1:]) for s in effect.gradient or DEFAULT_GRADIENT]
    for j, name in enumerate(("Red", "Green", "Blue")):
        src = ("r1", "g1", "b1")[j]
        if kind == "grade":
            gray = "(0.2126*i1+0.7152*i2+0.0722*i3)"
            target = f"min(1,max(0,{gray}+(i{j + 1}-{gray})*n4))"
        elif kind == "vignette":
            target = f"{src}*(1-n4*i1*i1*(3-2*i1))"
        elif kind == "look":
            ramp = [str(stops[0][j] / 255)]
            for k, (a, b) in enumerate(zip(stops, stops[1:])):
                ramp.append(f"({(b[j] - a[j]) / 255})*min(1,max(0,i1*{len(stops)-1}-{k}))")
            target = f"{src}+n2*({'+'.join(ramp)}-{src})"
        elif kind == "posterize":
            target = f"floor({src}*(floor(n2+0.5)-1)+0.5)/(floor(n2+0.5)-1)"
        elif kind == "flash":
            target = repr(color[j] / 255)
        elif kind == "invert":
            target = f"1-{src}"
        else:
            raise ValueError(f"Missing Fusion expression for {kind}.")
        result[name + "Expression"] = f"{src}+n1*({target}-{src})"
    return numbers, result


def _window(effect: Effect, frames: int, origin: str) -> str:
    """Keep layer visibility separate from the editable strength spline."""
    end = effect.end or frames
    if not effect.start and end == frames:
        return ""
    keys = {0: 0, effect.start: 1, end: 0}
    return "{" + ", ".join(
        f"[{origin}{t}] = {{{v}, Flags = {{StepIn = true}}}}" for t, v in keys.items()
    ) + "}"


def _bind(name: str, spline: str) -> str:
    return (f"{name} = comp:BezierSpline()\nkeys = {spline}\n"
            f"{name}:GetConnectedOutput():GetTool():SetKeyFrames(keys, true)")


def _track(name: str, value, frames: int, factor: int = 1, offset: float = 0, *, start: int = 0) -> str:
    if not isinstance(value, ScalarCurve):
        return f"{name} = {factor * value + offset!r}"
    return _bind(name, _spline(value, frames, factor, offset, "first + ", start))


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
        "local node, keys, path",
    ]
    for e in plan.effects:
        if not e.enabled:
            continue
        p = values(e)
        if e.kind == "opacity":
            # A generated black Merge background can silently set a smaller frame domain.
            script += ['node = comp:AddTool("Custom", -32768, -32768)', 'node.Image1 = current.Output',
                       'node.NameforNumber1 = "Opacity over black"', 'node.RedExpression = "r1*n1"',
                       'node.GreenExpression = "g1*n1"', 'node.BlueExpression = "b1*n1"',
                       'node.AlphaExpression = "a1"', _track("node.NumberIn1", p["value"], plan.frames)]
        elif e.kind == "transform":
            script += ['node = comp:AddTool("Transform", -32768, -32768)', "node.Input = current.Output",
                       _track("node.Size", p["scale"], plan.frames),
                       _track("node.Angle", p["rotation_deg"], plan.frames, -1)]
            if p["offset_x"] != 0 or p["offset_y"] != 0:
                script += ["node.Center = comp:XYPath()", "path = node.Center:GetConnectedOutput():GetTool()",
                           _track("path.X", p["offset_x"], plan.frames, 1, .5),
                           _track("path.Y", p["offset_y"], plan.frames, -1, .5)]
        elif e.kind in FUSION_CUSTOM:
            length = (e.end or plan.frames) - e.start
            numbers, expressions = _custom(e)
            script += ['node = comp:AddTool("Custom", -32768, -32768)', 'node.Image1 = current.Output']
            for i, (label, value) in enumerate(numbers.items(), 1):
                script += [f'node.NameforNumber{i} = "{label}"',
                           _track(f"node.NumberIn{i}", value, length, start=e.start)]
            script.extend(f'node.{field} = "{expr}"' for field, expr in expressions.items())
            gate = _window(e, plan.frames, "first + ")
            if gate:
                script.append(_bind("node.Blend", gate))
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

        def animation(field, keys, *, prefix=name):
            spline = prefix + "_" + field
            tools.append(f"{spline} = BezierSpline {{ KeyFrames = {keys} }}")
            return f'{field} = Input {{ SourceOp = "{spline}", Source = "Value" }}'

        def control(field, value, factor=1, offset=0, *, effect=e):
            if not isinstance(value, ScalarCurve):
                return f"{field} = Input {{ Value = {factor * value + offset!r} }}"
            keys = _spline(value, (effect.end or plan.frames) - effect.start, factor, offset, "", effect.start)
            return animation(field, keys)

        x = i * 130
        if e.kind == "opacity":
            op = "Custom"
            inputs = [f'Image1 = Input {{ SourceOp = "{previous}", Source = "Output" }}',
                      'NameforNumber1 = Input { Value = "Opacity over black" }',
                      'RedExpression = Input { Value = "r1*n1" }',
                      'GreenExpression = Input { Value = "g1*n1" }',
                      'BlueExpression = Input { Value = "b1*n1" }',
                      'AlphaExpression = Input { Value = "a1" }', control("NumberIn1", p["value"])]
        elif e.kind == "transform":
            op = "Transform"
            inputs = [f'Input = Input {{ SourceOp = "{previous}", Source = "Output" }}',
                      control("Size", p["scale"]), control("Angle", p["rotation_deg"], -1)]
            if p["offset_x"] != 0 or p["offset_y"] != 0:
                axes = [control("X", p["offset_x"], 1, .5), control("Y", p["offset_y"], -1, .5)]
                tools.append(name + "_XY = XYPath { Inputs = { " + ", ".join(axes) + " } }")
                inputs.append(f'Center = Input {{ SourceOp = "{name}_XY", Source = "Value" }}')
        elif e.kind in FUSION_CUSTOM:
            op = "Custom"
            numbers, expressions = _custom(e)
            inputs = [f'Image1 = Input {{ SourceOp = "{previous}", Source = "Output" }}']
            for j, (label, value) in enumerate(numbers.items(), 1):
                inputs += [f'NameforNumber{j} = Input {{ Value = "{label}" }}', control(f"NumberIn{j}", value)]
            inputs.extend(f'{field} = Input {{ Value = "{expr}" }}' for field, expr in expressions.items())
            gate = _window(e, plan.frames, "")
            if gate:
                inputs.append(animation("Blend", gate))
        else:
            raise ValueError(f"No Fusion mapping for {e.kind}.")
        tools.append(f"{name} = {op} {{ Inputs = {{ " + ", ".join(inputs) +
                     f" }}, ViewInfo = OperatorInfo {{ Pos = {{{x},0}} }} }}")
        previous = name
    return ('{ Tools = ordered() { ClipFlow = GroupOperator {\n'
            'Inputs = ordered() { MainInput1 = InstanceInput { SourceOp = "CFInput", Source = "Input" } },\n'
            'Outputs = { MainOutput1 = InstanceOutput { SourceOp = "' + previous + '", Source = "Output" } },\n'
            'Tools = ordered() {\n' + ',\n'.join(tools) + '\n} } }, ActiveTool = "ClipFlow" }\n')


def attach_script(plan: Animation) -> str:
    """Connect one group on the Fusion page only for a direct MediaIn to MediaOut graph."""
    data = setting(plan)
    return f'''local app = resolve or Resolve()
assert(app:GetCurrentPage()=="fusion", "Open the target clip on the Fusion page")
local c = assert(app:Fusion():GetCurrentComp(), "Open a Fusion composition")
local attrs = c:GetAttrs()
assert(attrs.COMPN_RenderStart==0 and attrs.COMPN_RenderEnd=={plan.frames - 1}, "Check origin and length")
assert(math.abs(c:GetPrefs("Comp.FrameFormat.Rate")-{float(plan.rate.fps)!r})<0.001, "Check frame rate")
local function single(kind)
    local found
    for _, item in pairs(c:GetToolList(false,kind)) do
        assert(not found, "Select a simple clip with one input and one output")
        found = item
    end
    return assert(found, "Missing " .. kind)
end
local src, dst = single("MediaIn"), single("MediaOut")
local original = assert(dst.Input:GetConnectedOutput(), "MediaOut must be connected")
assert(original:GetTool().Name==src.Name and not c:FindTool("ClipFlow"), "Existing effects detected")
local data = assert(bmd.readstring([==[{data}]==]), "Cannot parse ClipFlow group")
c:StartUndo("Connect ClipFlow group")
c:Lock()
local ok, err = pcall(function()
    c:SetActiveTool()
    assert(c:Paste(data), "Paste failed")
    local g = assert(c:FindTool("ClipFlow"), "Group missing")
    assert(g:FindMainInput(1):ConnectTo(src.Output), "Cannot attach group input")
    assert(dst.Input:ConnectTo(g:FindMainOutput(1)), "Cannot attach group output")
end)
if not ok then pcall(function() dst.Input:ConnectTo(original) end) end
c:Unlock()
c:EndUndo(true)
if not ok then error(err) end
print("ClipFlow group connected. Review before saving.")
'''
