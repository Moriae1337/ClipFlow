# Cut picture to an existing track

Keep approved music placement and fixed picture boundaries. For a supplied
track, inspect a short look_song range and music_cues around the action.
Compare attacks, activity and gaps. A beat grid can cross silence, a fallback
tempo can look plausible and a downbeat label can be heuristic. If the pause
works, let it breathe. Confirm an audible accent before moving a shot.

Choose the constraint first.

- A moment hit in plan_song signals intent. It does not place the action.
- For fixed cuts, keep cut_times in original song seconds, one per gap.
- For contact inside a shot, give try_cut the event's clip index, source
  second and target song second via events. Try an allowed source trim.
  If no trim preserves the action and locked dialogue, report the conflict.

Convert song time to preview time by subtracting the chapter's music start.
Keep media offsets on the source clock. Compare the predicted event and
cut_report with rendered frames around the target. Check the action with
sound at normal speed before claiming sync.
