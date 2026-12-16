# Keep the right revision through a cut

## Pick a scene

Use workspace paths. Check `inspect_scene(action="streams", video=...)` before preparation when language or stream order is ambiguous. Follow the selected video. Poll the same overview while preparing. For an overview returned as thinned, narrow the source range. Call `inspect_scene(video=..., shot=...)` with the actual ID. An overview alone does not record a reviewed shot.

For a fleeting event, use `review_edit(action="frames", options={"video":video,"timestamps":times})` around the transition. Compare with a listening window or a playable reel. Report missing playback. A frame sheet can establish an expression but cannot prove lip sync.

## One trial

Here is a shape for a short excerpt. Replace all example observations, times and IDs with evidence from the source.

```python
trial = plan_cut(
    video=video, audio=track, brief="Show the turn toward the door",
    chapters=[{"music_start":12, "duration":2, "source":[0,20],
               "story":"The sound attracts attention", "moments":[
                   {"shot":shot_id, "saw":"close: eyes shift left", "role":"notice the door"}]}],
    why="Opening excerpt", trial_chapter=0)
check_cut(plan=trial.plan)
```

Inspect the track first. Without a trial index, plan_cut saves the story only. Resolve draft, problems or missing evidence before using a trial path. For each later chapter give `previous` the earlier trial paths in order. For chapter review and preview, keep the same source revision.

- Source times locate a frame or word inside its recording.
- Song times position chapters, fixed boundaries and action targets. A moment's `hit` is a hint. To move a gesture inside a shot, try `timing={"events":[{"clip":0,"source_event":6.1,"target_beat":13.2}]}`. For a fixed boundary use `timing.cut_times` with one value per gap.
- Preview time starts at zero. Subtract the first included chapter's song start. Clip-local times and comparison-window anchors have their own origins.

For each `check_cut` question, inspect the indicated interval, answer first, last, fits when asked, bad and speech. For visible speech match each utterance to its line in song seconds. Report silent, wrong_speaker, desync or unknown when appropriate. Only report isolation as compared after listening to the same passage. Replace or re-time failed material and recheck.

## Handoff

1. `preview_edit(plan=trial.plan)` or `plans` in song order. Repeat unchanged during rendering. Resolve open issues. Only keep a permitted issue deliberately with an explicit reason.
2. Pass `preview.review_args` to `review_edit`. Inspect the actual preview with sound, then answer the questions including one speech verdict per clip. Do not accept a clip based on a model's predicted timing.
3. For a new mix give `mix_audio(action="from_cut", options={"plan":trial.plan})` the original trial path. Check scene status. Its audio plan is approximate. Recheck against the approved preview. Keep the approved file when that exact sound is required.
4. For export use `options={"cut":trial.plan,"audio_lock":final_mix.audio_lock}`, or `cuts` in order. Inspect preflight, then repeat with `render=True` in options. For a saved project use `plan` instead of `cut`. For a layered composition render `action="timeline"` with its latest composition path. Those outputs can differ.
5. Verify the actual delivery with file actions on `review_edit`. A previous trial verdict does not cover later changes.
