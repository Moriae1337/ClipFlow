---
name: clipflow-editing
description: Build or revise an edit in ClipFlow, from an AMV or highlight reel to a quiet scene. Choose shots, story order, musical timing and a satisfying ending. Route isolated audio, footage or graphics fixes to the matching skill.
---

# Make the change matter

Identify the brief, delivery format and locked choices. Resume the latest verified revision. For advice or analysis, stop before changing media. For full edits, carry the five MCP requirements through the export.

When two cuts compete, judge the intended emotion first, then story clarity and rhythm. Check where attention lands, screen direction and geography. Respect factual relationships and locked choices. For a substantial edit, test one alternative interpretation of the turning point. Change one decision at a time and keep the original on a tie.

## Find the turning point

- Ask whose experience we follow, what they want, and which visible or audible detail changes our reading. In a non-narrative edit, choose a change in energy, texture or scale. Use it to decide between equally attractive shots.
- In `inspect_scene`, scan a range, then inspect each selected shot by ID. Check the lead-in and aftermath. A hand relaxing after a catch may carry more relief than another angle on the catch. Keep a continuous performance when a cut would hide that change.
- If the opening feels like the middle, compare it with the earliest image that establishes a relationship or goal. A look followed by its target can do this faster than a wide shot. Keep a cold open when the missing fact creates a question the edit answers.
- If two shots make the same point, try removing one. Spend the time on a choice, reversal or consequence. When the brief depends on suspense, a reveal or a change of feeling, read [story and rhythm](references/story-and-rhythm.md) before choosing the opening and payoff. Use it also to diagnose a flat build.

## Choose a comparison for the scene

- For a character, relationship or conversation, read [emotional editing](references/emotional-editing.md) to compare what happened with how it was received.
- For an AMV about memory, rivalry or transformation, read [associative montage](references/associative-montage.md) to look for an echo between distant shots. Use it only if the material supports the connection.
- For changes of angle during movement, use [continuity and attention](references/continuity-and-attention.md) to join the action without a lost or doubled gesture.

## Cut picture and sound together

- With supplied music, inspect structure and local cues via `inspect_music`. Before fixing the climax, use [musical montage](references/musical-montage.md) to choose between a cut, a gesture and recognition.
- Use [sound design](../clipflow-sound-design/SKILL.md) to keep the viewer with the intended listener. Listen for a voice or environmental cue that gives away the reveal. Check visible speech against the chosen line.
- For movement, gaze or color, use [shot emphasis](../clipflow-shot-emphasis/SKILL.md). For titles and layers, use [motion design](../clipflow-motion-design/SKILL.md). Protect the first instant the viewer needs to see a change.

## Test the actual sequence

For a full edit, follow [creative finishing](references/creative-finishing.md) on the first playable draft before delivery.

Use `project_context` for missing capabilities or action guidance before scripting. For a music edit, build `plan_cut` from observed shots, request a trial with `trial_chapter` and pass its plan to `check_cut`. Follow [the handoff](references/handoff.md) for clocks, revisions, dialogue and multiple chapters. Without a track, use a supported direct operation with the requested source sound or silence.

Render checked trials with `preview_edit`. Watch the opening through the first change and the climax through the last reaction using `review_edit`. If a viewer would need your explanation, test one change in shot order, duration or sound. Keep the stronger revision. Carry the reviewed mix into `export_edit` and verify the delivered picture and sound. Report the editable source, file and any review limits.
