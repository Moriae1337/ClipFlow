# ClipFlow video project

Follow the user's brief. Preserve originals and approved edits. For a targeted fix, change only what the user requested.

Search the project and shared Library first. Preview matches in context, adapt a copy if needed and keep new components local.
Use the Library offer from `review_edit.workflow` to share only what the user selects.

## Choose how to work

- **MCP** searches the Library, prepares media with models and handles Live feedback. Use
  `edit_visuals.prepare_video` for silent retiming or reframing.
- **Python** assembles the cut, mixes audio and renders the result. Start with `import clipflow as cf`.
  Save scripts in `output/work/<edit-name>/`. Run `cf.Edit(fps=24)` from the project root at the chosen rate and keep existing editable plans.

See [INDEX.md](INDEX.md) for calls and a working script. Verify the final picture and sound.
Keep revision inputs and report anything you could not verify.

## Choose a skill

- `clipflow-editing` for full edits, including picture and sound
- `clipflow-picture` for motion, color, masks, effects and transitions
- `clipflow-sound-design` for dialogue, narration, music, SFX and mixing
- `clipflow-motion-design` for titles, graphics and 3D
- `clipflow-performance` for custom effects, generators and render optimization
- `clipflow-styles` for references and reusable styles
