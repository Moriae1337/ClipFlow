# Jugg timing and transforms

Listen for the difference between a pickup, a heavy hit and the space after it. With silent material use the onset, stop and follow-through of a gesture. Keep the strongest response for the change of energy. Preview through the next action.

## Build the move from the image

1. **Anticipation.** Find where the moving subject will land. A shoulder winding back can motivate a slight pull away. If the source already winds up, start from stillness.
2. **Contact.** Put the scale anchor on the detail that must stay legible. Accelerate toward it, letting the fastest travel fall just before the readable pose. A very short smear can cover travel. Remove it by the frame where the viewer needs the expression or contact.
3. **Recoil.** Let the first return travel farther than the next. Test one overshoot against a direct settle. If the camera appears to strike again, reduce the secondary displacement or remove it. Restore a neutral frame before the next independent accent.

A sweep that exits to the right can hand off to the incoming shoulder moving right. If the incoming shot is nearly still, compare a clean arrival with a brief optical compression at the exit. Preserve an intentional reversal when it marks a counterattack. A quiet held reaction needs no rebound.

## Inspect what a recipe does

Browse camera, shake and distortion separately via [visual search](effect-exploration.md). Expand the most promising join. Inspect outgoing, incoming and post operations, then compare the same accent with one component disabled. A recipe may already move, blur and shake the picture. If only the blur helps, keep the useful component and recheck the join. Check for seams when the incoming footage has no spare frames.

## Tune a transform

On a fitted square-pixel canvas, anchor and offset are fractions of width and height. Positive offsets go right and down. Scale is a ratio. Positive rotation is clockwise. The anchor is the pivot. Offset moves that pivot. Track a drifting target or shorten the move before it escapes.

For a test with a subject at 60% across and 40% down, compare this illustrative 10-frame stack to a fixed frame. The pose lands at local frame 3. The smaller rebound peaks at 7. Identity returns at 9. Refit to the observed event and edge room.

```json
{"effects":[{"kind":"transform","anchor_x":0.6,"anchor_y":0.4,"scale":{"keys":[
  {"at":0,"value":1,"outgoing":{"value":1,"influence":55}},
  {"at":0.3,"value":1.12},
  {"at":0.6,"value":1.01},
  {"at":0.7,"value":1.03},
  {"at":0.9,"value":1},
  {"at":1,"value":1}
]}}]}
```

Progress is local frame divided by duration. A key only at 1 lands past the last visible sample. To end neutral on an N-frame window, set the neutral value at (N−1)/N and repeat at 1. Inspect the sampled poses. A Bézier handle controls how the speed changes between keys. If the move floats before a sharp hit, tighten the lead-in. If it snaps at the end, ease the return.

Check corners, repeated edge pixels, headroom, pupil position and whether the next gesture starts on a steady image. A sharper contact often comes from removing motion on the landing frame.
