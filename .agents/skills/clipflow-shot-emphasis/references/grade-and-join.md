# Grade a shot and compare the join

Start with the reason for a change. Test one example on a copy at a time. The numbers below are starting points for comparison on SDR material.

## Recover detail or set a mood

For a 30 fps shot at [1, 2) seconds, compare it with both neighbors. Sample actual frames and check the picture alongside the measurements.

```python
compose_layers(action="color", options={
    "video": video, "timestamps": [0.9, 1.1, 1.5, 1.9, 2.1]})
```

Choose one grade. The curve points are normalized input and output pairs.

- **Night close-up.** A dark jacket loses folds but the sign and face already match. Lift low values from 0.20 to 0.24 and hold black and upper tones. Back off if line art turns gray. Clipped detail cannot be recovered by this curve.
  `{"curves":{"master":[[0,0],[0.2,0.24],[0.6,0.6],[1,1]]}}`
- **Tense buildup.** Try slightly stronger contrast and quieter colors before a bright reveal. Start with `{"contrast":1.06,"saturation":0.90}`. Compare with the ungraded cut. Reject crushed shadow detail or a lost costume color.
- **Warm recollection.** Raise red and lower blue in the midtones. Keep the endpoints fixed. Try `{"curves":{"red":[[0,0],[0.5,0.53],[1,1]],"blue":[[0,0],[0.5,0.47],[1,1]]}}`. Reduce the shift if faces turn orange. Preserve intentionally cool memories.

Use the chosen object as g. Grade preview takes seconds and flat controls. Adjustment takes output frames and nested grade. For the example, 30 frames start at frame 30.

```python
compose_layers(action="grade", options={"video": video, "start": 1.0, "end": 2.0, **g})
shot = compose_layers(action="adjust", options={
    "video": video, "layer_id": "shot", "start_frame": 30,
    "duration_frames": 30, "grade": g})
```

Use actual shot bounds. For an existing composition, pass its latest composition path instead of video to adjust. Preview the returned composition. Check frames 29, 30, 59 and 60 for unintended jumps. For grade preview check SDR BT.709 matrix, primaries, transfer, supported pixel format and known range. If tags are missing, report the limitation and verify the source interpretation before grading. Never relabel unknown footage by guesswork.

## Join two shots

Compare a straight cut with one recipe. These examples use 30 fps and a centered join. Fit the duration to the visible action. The example frames cover a short pan, a longer crossing and a more gradual dissolve.

| Cue | recipe_id | Frames | Needed tail / head | Reject when |
|---|---|---:|---|---|
| Both angles sweep in the same direction | transition:whip_pan | 8 | 4 / 4 | The push reverses travel or blur hides contact |
| A foreground edge sweeps across the frame | transition:linear_wipe | 10 | 5 / 5 | The wipe runs ahead of the edge or cuts a face |
| A bright reflection connects two moments | transition:glow_dissolve | 12 | 6 / 6 | Overlapping faces double or highlights wash out |

For the first join in a two-shot trial with no existing transitions, use decoded MCP results as follows.

```python
fit = compose_layers(action="recipe", options={
    "recipe_id": "transition:whip_pan", "after_clip": 0, "frames": 8})
```

Inspect timing_warnings and required_at_cut. Verify the outgoing shot continues cleanly after its trim and the incoming shot has clean frames before its trim, measured after retiming. Required counts alone cannot prove availability. Only after verifying sufficient frames on both sides:

```python
step = {**fit["transition"], **fit["required_at_cut"]}
trial = {**edit_plan, "transition_fps": 30, "transitions": [step]}
preview = explore_motion(action="render", options={
    "plan": trial, "width": width, "height": height, "fps": 30})
```

For longer edits preserve other transitions and check neighboring windows. If frames are scarce, refit and recheck or keep the straight cut. One or two total frames give a plain cut. Inspect effect_review.transitions for held_head, held_tail and review_seconds. Watch the approach and exit at speed with the intended sound. Preserve the winning plan in the final render. A transition preview does not update the approved mix.
