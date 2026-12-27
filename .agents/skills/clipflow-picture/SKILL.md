---
name: clipflow-picture
description: Everything done to a shot in ClipFlow - reading the footage, time remapping, RIFE or FILM motion interpolation, color, masks for any object, camera movement, visual effects, shakes, blur, overlays, blending, transitions and custom looks. Use for every full edit and whenever the picture is changed or fixed.
---

# Picture

Work in this order. Drop a result only after seeing it on the real frames.

## 1. Read the shots

Open shots and their neighbors with `inspect_scene`, step through the action with `review_edit.frames`. Find where the action starts, lands and settles, and where movement and light go.

## 2. Speed and motion

Change the speed inside shots, shape it with curves and make movement smoother.

- **Time remap:** put `clip.time_map` keys on those frames, render with `explore_motion.render`. Keep synced speech at normal speed.
- **Bezier curves:** give every speed and effect key `incoming` and `outgoing` handles. Without them the change jumps.
- **Camera movement:** push in, pull out, pan or follow the action with `transform` keys. Find fast moves in the catalog.
- **Smoother motion:** set `clip.interpolation` to `rife` or `film` with a `clip.time_map`. At normal speed also render at a higher `fps` than the footage. Check for double outlines.

## 3. Color

Grade every full edit: match neighboring shots and set the mood. Measure with `compose_layers.color`, try with `compose_layers.grade`, apply with `compose_layers.adjust`. If you cannot see the difference, go further.

## 4. Segmentation

Make masks to work on parts of the frame separately.

1. `compose_layers.segment`: put a `box` around any object, get a mask.
2. `compose_layers.sequence`: check it in motion, fix with `compose_layers.correct`.
3. `compose_layers.adjust` with `mask`: change only the object, or everything else with `invert: true`.
4. `compose_layers.add` with the inverted `mask`: place a layer behind the object.

## 5. Effects

Add effects. Match their kind, strength and number to the edit.

1. `compose_layers.catalog`: describe in English what should be seen.
2. `compose_layers.audition`: compare two or three on the real frames.
3. `compose_layers.adjust`: apply the best, with its peak where the action lands. For a one-frame effect set `duration_frames: 1`.

Use shakes and blur in dynamic edits. Find them in the catalog.

## 6. Layers and blending

Build the look in layers over the video.

- **Adjustment layer:** `compose_layers.adjust` changes everything below it for a chosen time. Set its strength with `opacity` in `compose_layers.update`.
- **Overlay:** find light, dust, texture or other footage in the catalog and place it with `compose_layers.add`.
- **Blending mode:** set `blend_mode` in `compose_layers.add`: `screen` and `add` brighten, `multiply` darkens, `overlay` and `soft_light` add contrast. Add the same video again as a layer to blend it with itself.

## 7. Transitions

Add transitions between shots and mix them with straight cuts.

Find one in the catalog with `category: "transition"`. Compare on the cut with `compose_layers.audition` and `cut_frame`, fit a catalog one with `compose_layers.recipe`.

## 8. Your own looks

Create your own effects, transitions and colors, and mix them with catalog ones.

- **Effect:** write it with `compose_layers.pixel_code`, or in Python with `EditSources.render` if that is not enough.
- **Speed:** pass the output width and height to `compose_layers.pixel_code`. Compare `ms_per_frame` on the same engine separately from startup (`compile_ms`). For slow passes or custom Python effects and overlays, see [performance](references/performance.md).
- **Transition:** put your effects on the `outgoing` and `incoming` shots, and on both together with `post`.
- **Color:** shape curves, gradients and separate hues in `compose_layers.grade`, or write the color in `pixel_code`.

Compare them with catalog ones in `compose_layers.audition`. Keep a good effect stack or transition for later edits with `compose_layers.save_recipe`.

## 9. Check

Look at the changed frames after each change and at the whole exported file before delivery, with `review_edit.frames`.

## Pitfalls

- After changing speed or framing, track the mask again.
- For a freeze, let `source` advance slightly between two keys.
- The default `camera_shake` swings along one line. Set `seed` and `cross_ratio` for a natural one.
- A transition needs spare frames on both sides of the cut.
- If the catalog replies `semantic: "loading"`, search again later.
- If a grade is refused for missing color tags, tell the user.

## Beyond this guide

This guide is a starting point, not a limit. Invent your own effects, movements, looks and techniques, and combine the tools in ways not described here.
