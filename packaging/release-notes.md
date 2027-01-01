## ClipFlow 0.1.0

Agents now edit in plain Python with `import clipflow as cf`. MCP tools cover what is hard to script: masks,
motion interpolation, stem separation, upscaling, Library search, voice-over and Live review.

### New
- `import clipflow as cf` is the whole script interface. `cf.Edit` renders the video and `cf.fx` has ten picture effects.
- Ten built-in sounds (`cf.sfx`) and five processors for recordings (`cf.afx`).
- Windows Setup can register ClipFlow in Codex, Claude Code and Gemini.
- Model downloads retry after network errors and say whether the network, the server or the disk failed.

### Fixed
- Opening a note while playback was starting no longer leaves the video running past the marked frame.
- A failed render reports FFmpeg's own message, such as a full disk.
- Local models explain when the computer runs out of free memory.
- Reports show non-English folder names correctly in the installed Windows app.

### Before you upgrade
- `clipflow.sdk`, plan-based `edit_visuals.render` and the `clipflow blender` command are gone.
  Scripts that use them need version 0.0.2 or an update to the new calls in `INDEX.md`.
- ClipFlow updates its skills in your projects at the next start. Files you edited or deleted stay as they are.
- Live versions, notes and the Library stay in place. Local sounds are indexed again on the first search.
