# Cut to a supplied track

Inspect the whole track with `inspect_music`, then a short window. Use `action="cues"` for additional context. Compare attacks, activity and gaps with the actual sound. A grid can cross silence, a fallback tempo may look credible and a downbeat can be heuristic. Leave an expressive pause alone.

Decide what is fixed before making a trial through `plan_cut`.

- A moment's hit expresses an intention. Inspect the realized placement.
- For fixed boundaries use timing.cut_times in absolute song seconds, one per gap.
- For contact within a shot use timing.events with clip, source_event and target_beat. Protect the action span and locked lines. When the gesture cannot fit, try another shot or explain the conflict.

Subtract the first included chapter's music start to convert song time into preview time. Recording offsets remain on the source clock. Compare the predicted event and cut_report with `review_edit.frames` around the target. Review motion and sound together at speed before claiming sync.
