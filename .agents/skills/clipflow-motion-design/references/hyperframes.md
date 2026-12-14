# HyperFrames in ClipFlow

## Prepare the scene

Inspect the connected MCP tools, schemas and graphics capabilities.
Configured paths alone do not prove Chrome can render. Use the installed
version's references for runtime details. Report unavailable operations.
Keep a trusted index.html and its local dependencies in a dedicated scene
folder. Declare scripts, fonts, images and child files relative to it.
Do not serve the workspace root. Confirm execution of trusted code through
the client. Input verification does not sandbox JavaScript.

Use DOM and CSS for shaped text and layout, SVG for paths, Canvas for
fields and GSAP for timed properties. Combine them where useful. Use native
sub-compositions when reuse helps. Test variable forwarding at the child
rather than assuming a root edit reaches every instance.

## Drive one scene clock

Match the composition ID to its paused timeline registry key. Set initial
states explicitly. Register after building the timeline and resolving
required assets. For a Canvas draw from the requested time. If using
hf-seek, check whether the installed validator also requires timeline
registration. Avoid competing writers on the same property. Register
child timelines independently when the runtime already drives them.

Bind editable inputs to declared variables and use them in the drawing
logic. Wait for the actual font before fitting text. Check the structured
result of check --json, including ok and findings. Inspect warnings in
context. A full-bleed field may legitimately touch a frame edge.

## Publish a revision

Use render_graphics for a new silent transparent overlay. Match the actual
scene dimensions, rational rate and frame count. Pass all controls intended
for later edits. Prefer lossless for exact overlay comparisons. Full-frame
opaque video belongs in the normal clip workflow.

Use inspect_graphics_source before a revision. For rerender_graphics,
send existing top-level keys only. Omitted keys stay unchanged and nested
objects are replaced in full. If a new control requires source edits,
render the working copy as a new source. Honor cancellation. A render
does not change the timeline. After review use replace_layer_source on
the intended layer when requested. Check the final integrated picture.
