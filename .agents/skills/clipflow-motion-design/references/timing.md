# Keep an event on cue

Choose the visible event. A title lands when its last required glyph settles.
A wipe may land when the eye clears the edge. If you only have a marker,
report alignment to it and leave audible sync open.

## Changing the words

Measure the shaped line after fonts load. Check the largest moving pose,
including glow and overhang, in the delivery crop. Keep joined scripts and
combining marks intact. Try a phrase together if individual letters disrupt
reading. Count reading time from the last necessary word becoming legible.

For equal travel times, divide the time left after travel by the number of
gaps between groups. One group has no delay. If travel fills the window,
move groups together. If travel exceeds it, revisit duration or the start.

## Changing the timing inside a locked layer

At equal constant rates with frame-aligned trims and forward 1× playback,
use zero-based frames.

    source_event = first_retained_source_frame + project_cue - layer_start
    preview_event = project_cue - preview_first_project_frame

For speed changes, reverse, loops, freezes or mixed rates follow the actual
output-to-source map and presentation timestamps. Check which occurrence
survives the trim. The end of a half-open range is excluded.

Check the integrated frame before, on and after the cue. For an exact hold,
compare every required frame and the boundaries. Inspect parent transforms
and fractional positions if text drifts. Check full-frame alpha throughout
required empty intervals. Confirm frame rate, count, duration and tracks.
