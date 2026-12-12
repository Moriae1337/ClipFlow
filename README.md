# ClipFlow

AI-assisted first-cut generator for video editors.

## Editing through MCP

Use Python 3.10+ for the MCP server. Install the extras below, prepare the local
encoder, then configure your MCP client to launch the following stdio command
with the project environment active. Use an absolute path to the executable
if the client runs outside that environment.

~~~powershell
.\.venv\Scripts\clipflow-mcp.exe --workspace C:\Projects\ClipFlow
~~~

Keep media and outputs inside the workspace. ClipFlow sends model requests to
the connected agent. It needs no provider API keys or `.env` file. The agent
receives the requested context and scene cards.

| Previous workflow | Current entry point |
| --- | --- |
| `clipflow generate` for a short cut | `start_edit(videos=["source.mp4"], audio="music.wav", brief="Portrait", duration=20)` |
| Whole song or music longer than 40 seconds | `start_song_edit(video="source.mp4", audio="song.mp3", brief="Portrait")` |
| `generate-library --ai-fusion` | `start_batch` for a folder, or offline `generate-library --prepare-fusion` followed by `--fusion-response` |
| `audit-library-cut --ai-audit` | `prepare_cut_audit`, `get_cut_audit_request`, `get_cut_audit_card`, `submit_cut_audit_response` |
| Panel generation | Start an MCP edit, then use `import_edit_to_ae` or import a saved plan in the panel |

Poll `get_edit_status`. For each pending request use `get_model_request`, inspect
the evidence, then call `submit_model_response`. Use `max_model_requests` to
bound requests. For short edits use `render_edit` when the plan is ready.
Song jobs join chapters and render automatically. Batch jobs use their own
`get_batch_status`, `get_batch_model_request`, `get_batch_scene_card` and
`submit_batch_model_response` tools. Supply `model` only when the connected
agent's identity is known so cached answers can be reused correctly.

For Agent Cut, inspect footage and music with `prepare_source`, `look_source`,
`look_shot` and `look_song`. Build and review a sequence with `try_cut` and
`check_cut` before rendering with `apply_cut`.

Song jobs optionally accept `vision_provider="local"` for a local Chat Completions
server such as LM Studio, Ollama or llama.cpp. Set `local_url` and `local_model`
if discovery is ambiguous. The default `model_scope="images"` keeps editorial
requests with the agent. Use `model_scope="all"` to run all song model requests
on that server.

### Sound libraries

Use `list_sfx_providers()` to inspect enabled sources. By default `search_sfx("deep whoosh")`
searches the workspace folder `sfxs`. Request online metadata explicitly with
`search_openverse_sfx("whoosh")`. Verify rights at the original listing.

For custom sources set the MCP server environment variable `CLIPFLOW_SFX_CONFIG`
to the absolute path of a trusted TOML file. The server reads it on each sound request.
Keep it outside shared projects. Omitted built-ins retain their defaults.

```toml
[sfx.local]
folders = ["sfxs", "my-sounds"]

[sfx.openverse]
enabled = false

[sfx.studio]
enabled = true
plugin = "studio_sounds"
api_key_env = "STUDIO_SOUNDS_KEY"
require_confirmation = true
```

Install only trusted packages in the MCP Python environment. Plugins run in the
server process with its permissions. The example above requires a separate package
with the following registration in its own `pyproject.toml`.

```toml
[project.entry-points."clipflow.sfx"]
studio_sounds = "studio_sounds:Library"
```

```python
# studio_sounds.py
class Library:
    def __init__(self, api_key):
        self.api_key = api_key

    def search(self, query, page, limit):
        rows = [{"title": "Air whoosh", "duration_ms": 320}]
        matches = [row for row in rows if query.casefold() in row["title"].casefold()]
        start = (page - 1) * limit
        return matches[start:start + limit], start + limit < len(matches)
```

Omit `api_key_env` for factories that take no arguments. Keep credentials in
the server environment. Return a list of JSON objects with a string title and
a boolean indicating more pages. Never return credentials. Use
`search_provider_sfx(provider="studio", query="whoosh")` for one source.
Plugins default to disabled. Enabled plugins request MCP client confirmation
for each search by default. Unsupported clients cancel the request. Set
`require_confirmation = false` only for trusted searches you allow unattended.
Client approval may be automated. Use only search plugins that do not incur
charges or acquire media. Billing and paid generation are outside this interface.

### Comparing title fonts

Use `list_fonts(query="montserrat")` to find candidate names in the rendering
host's standard font directories. An empty query lists all names in pages.
Pass `next_offset` as `offset` for the next page.

Call `preview_fonts(text="TOJI / ТОДЖІ", fonts=["Impact", "Montserrat ExtraBold"])`
with 1–8 names from that host. The JPEG compares the same plain title in order.
Check `selected_faces` against each requested name. FFmpeg can substitute a
whole font even when `glyph_fallback_reported` is false. An empty face list
means the renderer supplied no usable names.

Use `measure_text(text="HOLLOW PURPLE", font="Anton", font_size=160, spacing=4, outline=3)`
to measure one plain line (1–64 characters) before placing it. The renderer
measures visible pixels including the outline at 1:1 ASS script resolution.
Use an inline `\fsp` tag for negative spacing. Check `font_diagnostics` for
fallbacks. Large temporary masks may exceed the measurement budget.

For `\an5\pos(x,y)`, add the horizontal bounds to x and the vertical bounds
to y. Right and bottom are exclusive. To place the first visible pixel column
at 84 and the first visible row at 608, use `x = 84 - bounds.left` and
`y = 608 - bounds.top`. Measure before scaling, animation, shadow or blur.

For an animated composition, use `measure_overlay(overlay="titles.ass",
timestamps=[0.05, 0.1, 0.5], width=1920, height=1080)`. Supply the video
size before preview scaling. The tool samples 1–16 ASS times in seconds,
rounded to milliseconds, without a video input. Each `visible_bounds`
encloses all nonzero alpha pixels across layers, including faint shadows.
Right and bottom are exclusive. Review `font_diagnostics` for substitutions.

The second pass adds half a frame on each side. It checks that the alpha
mask inside the frame matches the original before reporting overflow.

| Sample status | Interpretation |
| --- | --- |
| `measured` | `bounds` and pixel overflows describe the content detected within the expanded canvas. |
| `empty` | Neither pass found any pixels. Content entirely beyond the probe can go undetected. |
| `padding_limit` | The drawing reaches the outer probe edge. Clipping is confirmed, but its extent is unknown. |
| `visible_only` | Only the native pass is available, e.g. for vector clips, odd dimensions or missing PlayRes. |
| `layout_mismatch` | Expanding the script changed the in-frame mask. Use only `visible_bounds`. |

Unknown values are null. Sampling cannot rule out clipping between times.
Use `preview_overlay` to check the actual ASS styling over the footage, then
call `render_overlay` with the original video and ASS paths for a fresh MP4.

For ASS, both replies include `font_diagnostics.selections` from the actual
render. Each row groups a requested font, weight and slant with selected
faces and warnings. Review `possible_font_substitution` when the first face
name differs from the requested name after normalization. This is a hint
because internal font names can differ. `glyph_fallback_requested` reports
a lookup for another font. `missing_glyph` reports that the lookup failed.
The logged codepoints may cover only the first character that triggered a
lookup. Empty selections mean no evidence. Check `truncated` for omitted
entries. Warnings never change the styling or block export.

### Offline CLI

Run `clipflow --help` to list commands. `describe-scenes` and `describe-source`
prepare cards only. MCP edits request missing descriptions and visual checks.
`search-source` searches indexed descriptions locally, without `--verify-visual`.
`attribute-speakers` prepares evidence or accepts a saved `--response`.
The CLI no longer accepts cloud provider, model, key or request-timeout flags.
Existing music interpretation recordings remain readable. Python callers of
`interpret_music` supply an explicit `dispatch` callable for cache misses.

## Local search setup

Catalog generation checks the local encoder before requesting descriptions. Install the semantic extra
and download its pinned weights once (public model weights, not source footage):

```bash
uv sync --extra semantic --extra mcp
uv run --extra semantic --extra mcp python -c "from huggingface_hub import snapshot_download; from clipflow.catalog.settings import MODEL, REVISION; snapshot_download(MODEL, revision=REVISION)"
```

Editing then loads these weights offline. Restart a running MCP server after updating.

## Offline verification

The supported Python floor is 3.9. Check import, schema and planning contracts per
interpreter (it installs nothing):

```powershell
.\.venv\Scripts\python.exe scripts/check_python_support.py --python C:\path\to\py39\python.exe
```

Run the offline suite (excludes real FFmpeg rendering):

```powershell
.\.venv\Scripts\python.exe -m pytest -q --capture=sys --ignore=tests/test_ffmpeg_renderer.py --basetemp=.pytest_cache/offline-suite
```

New code imports canonical feature modules (`clipflow.planning`, `scenes`, `music`,
`dialogue`, `rendering`) and shared `clipflow.contracts`; application and bootstrap own
cross-feature composition. `VideoAnalysisCache` remains the one facade exception.
Refactors keep schema JSON, prompt literals, cache keys, time axes and failure order.
