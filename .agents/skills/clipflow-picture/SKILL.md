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
- **Slow motion:** slow the action with `clip.time_map` keys around its peak and turn `interpolation` on if the frames stutter.
- **Reverse:** in fast edits, try a short gesture forward to its peak on a beat, then back. Consider combining it with slow motion and RIFE. Give the next `clip.time_map` key a lower `source`, as in the example below. `source_start` and `source_end` are the lowest and highest `source`. The shot's own sound is left out.

### Many shots in one call

`explore_motion.render` takes the whole sequence as one plan. Each clip carries its own speed, crop, camera and effects, so do not cut and draw shots in a script of your own. It would lose interpolation and the editable plan. Write a script only for a step ClipFlow cannot do, and bring its result back as a clip.

```json
{"width": 720, "height": 1280, "fps": 30, "plan": {"music_path": "song.wav", "music_end": 0.7, "clips": [{
  "asset_path": "source.mp4", "source_start": 12.0, "source_end": 12.3, "timeline_start": 0, "timeline_end": 0.7,
  "time_map": {"keyframes": [{"at": 0, "source": 12.0}, {"at": 0.35, "source": 12.3, "incoming": {"speed": 0}},
                             {"at": 0.4, "source": 12.3}, {"at": 0.7, "source": 12.0}]},
  "interpolation": "rife",
  "framing": {"x": 0.45, "y": 0.5, "zoom": 1.1},
  "effect_stack": {"effects": [
    {"kind": "transform", "scale": {"keys": [{"at": 0, "value": 1.3}, {"at": 0.25, "value": 1.0}, {"at": 1, "value": 1.15}]}},
    {"kind": "directional_blur", "angle_deg": 90, "length": {"keys": [{"at": 0, "value": 0.06}, {"at": 0.2, "value": 0}, {"at": 1, "value": 0}]}},
    {"kind": "pixel_code", "code": "...", "params": {}}]}}]}}
```

- `framing` crops the original pixels to the output shape. Do not enlarge a letterboxed picture with `transform`, it turns soft.
- Effect keys run from 0 to 1 over the clip. Two shots can share one `effect_stack`.
- For a still picture, make a short video of it with FFmpeg first and use that as the clip.
- To repeat a passage, repeat its clips at the new times.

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

Small accents that are easy to forget:

- **Grain or noise:** `grain` on the finished video, or per shot in `pixel_code`: `n = (noise(x * 0.83 + frame * 37.7, y * 0.83 + frame * 91.3) - 0.5) * amount`, added to all three colors, with `amount` from 0.04 to 0.12. Judge it on an enlarged flat area and in motion. It should change every frame without hiding faces.
- **Flicker:** `strobe_light`, or uneven brightness keys for a softer one. Keep it to short moments.
- **One-frame accent:** `flash`, `animation:one_frame_negative`, or a single frame of another shot, placed on a hit.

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
- Read [clipflow-performance](../clipflow-performance/SKILL.md) before writing custom effects or procedural overlays.
- **Transition:** put your effects on the `outgoing` and `incoming` shots, and on both together with `post`.
- **Color:** shape curves, gradients and separate hues in `compose_layers.grade`, or write the color in `pixel_code`.

Compare them with catalog ones in `compose_layers.audition`. Keep a good effect stack or transition for later edits with `compose_layers.save_recipe`.

## 9. Check

Look at the changed frames after each change and at the whole exported file before delivery, with `review_edit.frames`.

## Pitfalls

- After changing speed or framing, track the mask again.
- For a freeze, repeat the same `source` in two keys. A handle with `speed: 0` eases into or out of the stop.
- The default `camera_shake` swings along one line. Set `seed` and `cross_ratio` for a natural one.
- A transition needs spare frames on both sides of the cut.
- If the catalog replies `semantic: "loading"`, search again later.
- If a grade is refused for missing color tags, tell the user.

## Beyond this guide

This guide is a starting point, not a limit. Invent your own effects, movements, looks and techniques, and combine the tools in ways not described here.
