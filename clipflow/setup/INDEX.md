# ClipFlow

Keep originals and approved locks. Use workspace-relative paths and measured bounds.

- **SAM** `edit_visuals(action="segment", options={"video":"shot.mp4","start_frame":0,"duration_frames":24,"seed_frame":0,"box":[20,10,90,70],"sheet":true})`. Box pixels are left, top, right, bottom. Check drift with `sequence` and fix with `correct`.
- **RIFE** `edit_visuals(action="render", options={"fps":24,"plan":{"music_path":"sound.wav","music_end":1,"clips":[{"asset_path":"shot.mp4","source_start":0,"source_end":0.5,"timeline_start":0,"timeline_end":1,"speed":0.5,"interpolation":"rife"}]}})`. Check edges and occlusions. Timeline times use the music clock.
- **Stems** `prepare_audio(action="separate", options={"path":"song.wav","start":0,"end":2,"model":"demucs"})`. Test a short interval first.

## Reuse

Search project and shared Library by intent, synonyms and tags. Preview in context. Adapt a fit before creating. Report inaccessible sources.

```python
from pathlib import Path
from clipflow.core.workspace import Workspace
from clipflow.setup import settings

settings.apply()
ws = Workspace(Path("."))
```

- Find effects, transitions and graphics with `edit_visuals.catalog`. Filter by `category="custom"` or `types=["overlay"]`. Compare on real frames with `clipflow.sdk.audition`.
- Use `prepare_audio.search` for local SFX. Check Library folders `audio-effects/`, `motion-presets/`, `color-presets/` and `styles/`. Review code before running it.
- Ask before saving. Keep editable source, searchable metadata and verify discovery. See [Python examples](.agents/skills/clipflow-editing/references/python.md) for recipes, generators, masks and project renders.

Verify picture and sound. Publish Live revisions with `review_edit.workflow` using `op=publish`, `video` and `why`. Deliver the MP4 directly.
Run `clipflow doctor --full` to check configuration. Verify Fish Audio access via `search_online.fish_status`.
