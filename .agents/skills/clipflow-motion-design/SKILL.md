---
name: clipflow-motion-design
description: Design, animate and refine editable motion graphics for ClipFlow. Use for animated typography, titles, graphic overlays, logo animation, visual effects and procedural animation.
---

# Motion Design

## Understand the scene

- Identify the intended emotion, narrative purpose and visual focus.
- Review the available footage, surrounding edits and timing.
- Respect the requested visual direction and delivery format.
- Preserve intentional stillness and negative space.
- Consider whether additional motion improves the scene.

## Design the motion

- Establish visual hierarchy, composition and readability.
- Consider scale, depth, perspective, lighting and material.
- Match movement to the intended weight, energy and character.
- Use anticipation, acceleration, easing and follow-through
  where appropriate.
- Coordinate secondary motion with the primary action.
- Allow sufficient time to recognize and read important elements.
- Avoid competing accents and unnecessary visual complexity.

## Choose the implementation

- Choose techniques according to the creative requirements
  and available rendering capabilities.
- Use ClipFlow for editorial placement, layer transforms,
  masks, blending and timeline operations.
- Use the graphics engine for internal scene animation.
- Check available capabilities before selecting an integration.
- Read [HyperFrames Integration](references/hyperframes.md)
  when creating, rendering or revising HyperFrames graphics.
- Combine techniques when they improve the result.
- Preserve the user's requested tools and workflow.

## Build editable graphics

- Read [Editability](references/editability.md)
  when designing reusable controls, revising graphics
  or preserving editable source projects.
- Keep editable source files separate from rendered media.
- Expose meaningful creative controls as scene parameters.
- Connect each exposed parameter to actual scene behavior.
- Preserve local assets and declared dependencies.
- Keep animation reproducible at a requested frame.
- Use deterministic randomness for procedural animation
  when reproducibility is required.
- Preserve previous revisions for comparison and recovery.
- Execute only trusted scene code with required confirmation.

## Synchronize

- Identify meaningful visual and editorial events.
- Distinguish scene-local time from project timeline time.
- Respect the exact frame rate, duration and timing anchors.
- Coordinate visual accents with existing picture and audio.
- Preserve existing audio and editorial decisions unless
  the requested change requires modifying them.

## Integrate

- Inspect existing graphics sources before revising them.
- Reuse existing parameters when they support the requested edit.
- Identify changes that require editing the source scene.
- Preserve layer identity, masks, keyframes and composition.
- Review a new render before replacing an existing layer source.
- Keep editable project data available after delivery.
- Flatten graphics only when requested.

## Review

- Inspect relevant entrance, action, hold and exit frames.
- Review playback when available.
- Check readability, motion continuity and synchronization.
- Check transparency and edge quality where applicable.
- Verify frame count, timing and relevant render properties.
- Compare revisions against the original creative intent.
- Distinguish measured results from visual observations.
- Report anything that could not be verified.
