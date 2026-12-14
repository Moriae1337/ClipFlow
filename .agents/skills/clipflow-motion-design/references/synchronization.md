# Synchronize to an event

## Pick a visible anchor

Distinguish preparation, first visible change, contact, completion and decay.
For a title landing on a cue, work back from the last required glyph settling.
For a wipe revealing a face, the useful cue may be the eye clearing the edge.
Preserve a deliberate lead or delayed reaction. A faint first pixel is weak
evidence of a perceptible hit.

If sound is available, listen for the relevant transient or motion rather
than assuming the loudest sample marks contact. Keep existing tracks and
silence unless the user requests an audio change. If only a marker is
available, report alignment to that marker. Audible sync remains unverified.

## Put the cue on the right clock

Record units and origins before arithmetic. At matching constant rates,
forward 1×, no loops, and frame-aligned trims, use zero-based indices.

    project = layer_start + (source_event - first_retained_source_frame)
    preview = project - preview_first_project_frame
    seconds = frame * fps_den / fps_num

For a newly authored untrimmed overlay subtract its placement from the
project cue to find the local event. Move the layer only if the whole action
should shift. If placement is locked, retime the relevant internal motion.
Check handles and cuts before moving either.

For mixed rates, reverse, loops, ramps, freezes or nested time maps use
the actual output-to-source mapping and presentation timestamps. Find the
desired occurrence. A skipped event may never appear, a freeze can span
many frames. Keep rational rates until choosing a displayed frame.
Use the requested rounding convention or report the closest achievable
time and residual. Treat the end of a half-open range as excluded.

## Verify the transition

Compare the frame before, at and after the event in the integrated output.
For an exact still hold, compare every required frame with the held pose
and check the preceding frame differs. A very small eased displacement may
round to the same pixels early. Check the next moving frame too when specified.
Review at normal speed with the mix when possible. If the result feels late,
compare timing alternatives with the artwork and mix fixed.
