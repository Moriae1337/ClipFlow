# HyperFrames Integration

## Choose the technique

- Use HTML and CSS for layout and typography.
- Use GSAP for coordinated animation and timing.
- Use SVG for vector artwork and path animation.
- Use Canvas for procedural graphics and particle systems.
- Combine techniques according to the creative requirements.
- Use native sub-compositions when they improve reuse or editing.
- Consult technical references matching the installed
  HyperFrames version when needed.

## Author the scene

- Keep index.html and local dependencies in a dedicated
  scene directory.
- Match the requested dimensions, frame rate and duration.
- Declare editable composition variables.
- Keep assets and dependencies local where practical.
- Preserve editable scene-specific source code.
- Use the existing ClipFlow graphics workflow for integration.

## Animate

- Register seekable timelines using the composition ID.
- Derive animation state from the requested scene time.
- Use deterministic randomness for reproducible effects.
- Initialize animation states explicitly.
- Avoid independent playback clocks during rendering.
- Verify asynchronous assets are ready before capture.
- Check compatibility with the installed runtime.

## Render

- Check the connected server's graphics capabilities.
- Use render_graphics for new transparent overlays.
- Use inspect_graphics_source before revising existing graphics.
- Use rerender_graphics for supported parameter changes.
- Preserve complete nested values when updating parameters.
- Use the lossless profile by default for transparent graphics.
- Keep overlay renders silent.
- Require confirmation before executing trusted scene code.

## Validate

- Run available composition checks before delivery.
- Evaluate warnings in the context of the intended composition.
- Inspect representative frames and the rendered result.
- Check seeking when animation depends on procedural state.
- Verify exact frame count and presentation timing.
- Inspect transparent edges against light and dark backgrounds.
- Distinguish animation onset from perceptible visual accents.
- Report differences between preview and final output.

## Integrate with ClipFlow

- Preserve the existing layer and its editorial settings.
- Review revised media before using replace_layer_source.
- Keep full-scene video and transparent overlay workflows distinct.
- Follow the existing ClipFlow graphics contract.
- Inspect available MCP tools and their input schemas.
- Use the connected server's advertised capabilities.
- Verify renderer availability before planning a render.
- Report unsupported operations explicitly.
