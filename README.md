# ClipFlow

Editing tools for agents working with local video and music.

[Video enhancement](docs/video-enhancement.md) compares detail crops and exports larger copies from the Qt player, MCP or Python.

## Repository and workspaces

- `clipflow/` contains the Python package and the CLI and MCP entry points.
- `scripts/` and `tests/` contain development checks and benchmarks.
- `docs/` and `article/` contain documentation and research records.
- `.agents/skills/` contains project skills. See [how to write and evaluate a skill](docs/skill-authoring.md).

A workspace is an existing directory selected with `--workspace`. It can be
separate from the checkout. Put inputs under it, for example in `media/`.
MCP creates new runs in `output/mcp/`. Paths that resolve outside the
workspace are rejected for media inputs. Existing workspaces can stay in place.

For example, with an existing workspace and the project environment installed,
run this command from the checkout on Windows.

~~~powershell
.\.venv\Scripts\clipflow-mcp.exe --workspace D:\ClipFlowData\Projects\Demo
~~~

ClipFlow exposes [14 editing workflows](docs/compact-mcp.md) by default.
Existing commands with `--compact` still work. The guide covers scene inspection, trial cuts,
voice and SFX comparisons, motion, graphics, review and export.

## Live preview

From your workspace, run `clipflow live` to open the local player. On Windows
this opens a native WPF window using Windows PowerShell and system codecs.
From this checkout run `.\.venv\Scripts\clipflow.exe live`. Press Space to
toggle playback, Home to restart, End to pause at the last frame and Left
or Right to step one frame. Hold Shift for ten frames, Ctrl for a second
or Alt for the previous or next known project cut.
Press F1, H or the `?` button for every key. Ctrl+T keeps the window on top
while you edit. Close the window to stop.

### Cross-platform player (preview)

`clipflow live --qt` opens a Qt window that runs on Windows, macOS and Linux
and plays sound. Install it with `uv sync --extra player` (PySide6, about
120 MB). On macOS and Linux `clipflow live` uses it automatically. It has
the same keys, notes, projects, settings and library as the Windows player,
except that Shift+Left/Right moves 5% of the clip instead of ten frames;
F1 lists the keys. In Library (Ctrl+L), Effects and Transitions share
the [MCP VFX catalog](docs/vfx-discovery.md). Search personal effects by
name, tag or description. New publications appear while the panel is open.
Python effects play their saved demo without importing the script. Built-in
effects, transitions and overlays loop on a short clip with a bypass switch.
Sounds, music and sound recipes have waveforms. Sources and saved scenes
play as video. Choose your own preview clip in Settings
(`CLIPFLOW_PREVIEW_VIDEO`).

The Qt player can also compare versions on one screen. C opens the previous
version beside the current one and Shift+C adds more, up to four in a 2x2 grid.
All pictures show the same moment: paused, each decodes its exact frame;
playing, each follows the main one within a couple of frames. A shorter
version shows its last frame marked "ended". Zoom and pan are shared. The
green frame marks the focused picture, whose sound plays and which Tab, notes
and keys act on; click a picture or press 1-4 to focus it. W turns two
pictures into a wipe split by a line you drag. Click a picture's V tag to
change, add or close versions.

### Native review on Windows

Use `clipflow live video.mp4` to start at V00 without an agent. Ctrl+O and
dropping a file into the player also open a local video. Live copies compatible
H.264 MP4s and uses FFmpeg for a playback copy of other supported video
(MP4, M4V, MOV, MKV, WebM and AVI). The original stays untouched.
Reopen the same unchanged file in the same workspace to return to its notes.
An imported movie is a flattened starting point. Source clips and editable
effects require the original project files.

Use `clipflow live --project path/to/workspace` to open its `output/live`
history. If that directory is absent, completed project previews under
`output/mcp` can seed it. Use a separate workspace per edit. A new
`--begin` session hides earlier versions and notes. Use the same workspace
for MCP to receive live events and automatic preview publications.

| Key | Native player action |
| --- | --- |
| M | Pause and enter a required comment. Enter saves and Esc cancels. |
| [ and ] | Set inclusive In and Out frames. M now comments on the range. Esc clears it. |
| L | Toggle loop playback over the marked range. |
| N | Show notes, view replies, jump to the original, compare, resolve or reopen. |
| Up / Down | Previous or next note on the current cut, including suggested matches. |
| Tab / Shift+Tab | Native player: toggle with the previous revision or V00. Qt player: next / previous version, round, at the same elapsed time. |
| C / Shift+C / W | Qt player: compare versions side by side, add a version, or wipe between two. |
| D | Qt player: list what changed since the previous version and mark it on the seek bar. ClipFlow computes the list from the project plan saved with each published version, or compares the pictures when there is none. Below it, in another colour, the agent's own workflow notes say why it made the version and what it checked. Your notes that the agent answered in this version come first, with its status and reply. |
| R | Qt player: replay the agent's journaled decisions in order across versions. ← → move between decisions; the player opens each decision's version at the first time the agent names, and named times are links. G still follows the agent live. |
| Ctrl+P | List projects and their earlier sessions, then open one in the same window. |
| Ctrl+, | Settings: what each feature needs and its next step, folders and the agent, and API keys. |
| Ctrl+L | Library: effects, transitions, sounds, music, overlays, analyzed sources and saved scenes. |
| Ctrl+T | Keep the player on top of other windows; press again to release. |

Frame numbers start at zero. Paused stepping uses decoded video timestamps,
including variable frame rates. Playback and loop timing depend on Windows
media scheduling. A temporary preview can also appear in the version list.
Known cut positions come from matching ClipFlow project plans.

The projects list shows the current workspace and each `output/<name>` that
has a Live history or finished MCP previews, newest first. Test and cache
folders stay hidden unless `show all` is checked. Opening a previews-only
project turns its previews into versions. Starting a new session or opening a
video records the current one, so it can be reopened from the right-hand list.
Media is never deleted. The agent still publishes only into its own workspace.

Settings live in `~/.clipflow/settings.json` (or the file named by
`CLIPFLOW_SETTINGS`). `clipflow` and `clipflow-mcp` read it at startup and fill
only `CLIPFLOW_*` variables that are not already set, so the environment and
an agent's MCP configuration still win. The settings tab shows the value the
Codex agent receives from its config. Restart the agent after a change.

API keys (Pixabay, ElevenLabs, Gemini, Fish Audio) saved under Accounts go to
the system credential store through `keyring`: Windows Credential Manager,
macOS Keychain or the Linux Secret Service. Without one, such as on a server
or in Docker, they go to `secrets.json` beside the settings file, readable
only by you, and the tab says so. They never go into `settings.json`, and the
tab shows only the last four characters. Both commands load them at startup;
a variable already set in the environment wins.

Run `clipflow live --check` to list what the player needs. PowerShell, PyAV,
OpenCV and NumPy are required; FFmpeg is needed for formats other than H.264
MP4. The player refuses to start without a required part and names the fix.

Notes live in `output/live/.feedback.sqlite3`. An agent sees open notes
through [review workflow](docs/codex-edit-workflow.md#live-comments).
Offline notes do not launch a model. The original revision remains attached
when a later edit moves or removes a shot. Source matches are suggestions.

To send notes to Codex or another MCP agent:

1. Connect the agent to `clipflow-mcp --workspace <project> --compact`.
2. Write notes in the player (M), then ask the agent to check Live comments.
   Notes reach the agent only through its own `review_edit` calls. Each workflow
   result includes open notes; `op=feedback` lists them on request. No hook
   or prompt carries note text.
3. The agent publishes a fix and replies with `addressed`, `needs_review` or
   `in_progress`. In the Qt player, D lists the answered note at the top of the
   new version's changes. You resolve or reopen it in the note list (N).

The green line shows playback. The amber marker shows the last agent event
on this revision. In the native player, click `agent` or press I for the public
note; in the Qt player, click the triangle to jump to it. Press G to
follow the agent on the newest revision, even before the first preview arrives.
The player pauses at each reported time and shows an arrow for a supplied image
point. Press G again, play, seek or select another version to stop tracking.

Use `clipflow live --begin "First cut"` to open a fresh Windows session that
hides previous renders. From a second terminal, `clipflow live --status "Checking dialogue"`
updates the public task without moving the playhead.

Open the Windows player in the same workspace as the compact MCP server.
Restart an older server and window once after upgrading. All 14 tools report
their actual calls automatically while the window is open on `output/live`.
In the native player, press I to see the last five events, even before a render. The local
`.activity.json` keeps 64 events with operation, call ID, timing, outcome
and optional revision IDs. It excludes tool payloads, raw errors and prompts.
This requires no model calls, tool arguments or extra MCP response content.

The server snapshots completed MP4 cuts, composition previews and full MP4
renders automatically. Source preparation and cut workers report completion
even if the client has yet to poll for the result. Repeated reports reuse the
same snapshot. Copies take local disk space and remain after closing Live.
Windows signals wake the player on changes. The playback clock and cursor
animation run locally. Closing the last window stops automatic publication.

G follows timecoded operations on a published MP4 or its unchanged original.
Examples include the last sampled frame, comparison baseline, audio range
start, color sample and segmentation seed with box center. Comparison markers
can include the supplied focus and intent. Actions without a matching video
clock update the status only. For scripts outside MCP, optional manual cues
still work on the latest revision.

```powershell
clipflow live --at 3.25 --point 0.48 0.52 --note "Check the hand silhouette against the light."
```

Use seconds and optional normalized x/y from the top left. The local
marker file retains the latest event and up to 31 preceding events from the
last five seconds of activity so the player can follow short bursts in order.

Use `clipflow live --browser` for the browser player (the default on other
systems), or `--no-open` to serve without opening a tab. This also works if
local policies prevent PowerShell scripts. Stop the browser server with
Ctrl+C in its terminal. Use `--port 0` to choose a free browser port.

For external renders or browser-only sessions, run
`clipflow live --publish path/to/draft.mp4`. This snapshots the file into
`output/live` under a unique name. You can also move finished MP4s into that directory.
Use a different filename for each revision. For a separate edit, pass the
same `--folder` to both commands. Only put previews in that folder. Local
processes can read the MP4s while the server is running.

The browser player checks for updates about once a second. Follow latest keeps the
playhead and pause state when possible. Select an older version to turn it
off. Restart or Play from start restarts the current version. Each viewer is independent.
Use H.264 MP4 with optional AAC audio. Updates happen
between renders. There is no remote access or per-frame streaming.

By default CLAP reads `.clipflow-models/clap/` in that workspace.
Set `CLIPFLOW_DATA_DIR` to an absolute path before starting MCP to share
installed weights. For example, in PowerShell:

~~~powershell
$env:CLIPFLOW_DATA_DIR = 'C:\Projects\ClipFlowData'
~~~

BandIt uses `models/bandit/` under that root, RIFE and FILM use
`models/interpolation/`, SAM uses `models/segmentation/`, and CLAP uses `models/clap/`.
`CLIPFLOW_MODELS_DIR` overrides the entire `models/` directory.
`CLIPFLOW_BANDIT_DIR`, `CLIPFLOW_VFI_DIR`, `CLIPFLOW_SAM_DIR` and `CLIPFLOW_CLAP_DIR` take
priority for their respective models. An unset or empty data root preserves
previous defaults. Workspace and output paths stay unchanged. No files are moved or downloaded.

### Named workspaces

For Codex editing sessions, copy [the editor instructions](templates/editor/AGENTS.md)
to `AGENTS.md` in the media project before starting Codex there. Merge with existing
project rules if present. Point ClipFlow MCP at the same directory. Registration
alone does not install instructions. The repository root instructions cover development.

Register each existing project directory once from the local CLI:

~~~powershell
clipflow workspace add toji "D:\Edits\Toji"
clipflow workspace add travel "D:\Edits\Travel"
clipflow workspace list
clipflow-mcp --workspace-name toji
~~~

Each server selects one root at startup. Start another process for another
project. There is no global active project or MCP operation for switching
or editing registrations. Use separate, non-nested directories. Named
registrations reject drive roots, the home directory, redirected paths
and directories whose filesystem identity changed since registration.

`clipflow workspace remove toji` forgets the name in
`~/.clipflow/workspaces.json`. It leaves the project and running servers
alone. Stop a running server to end its access. The existing explicit
`--workspace PATH` mode remains available to the launcher. The registry
is a convenience for trusted local users, not an OS sandbox. Processes
with shell or configuration access can still launch servers directly.

Use the same `CLIPFLOW_DATA_DIR` to share installed models. Catalogs and
caches keep their existing per-workspace namespaces. Media and outputs
remain project-local. Registration grants no new external media access.

### Shared asset directories

With `CLIPFLOW_DATA_DIR` set, defaults are `sfxs/`, `fonts/` and `overlays/`
below that root. Override any one for this OS user, even without a data root:

~~~powershell
clipflow assets list
clipflow assets set overlays "E:\My Overlays"
clipflow assets set sfx "D:\Sounds"
clipflow assets set fonts "D:\Type"
clipflow assets reset overlays
~~~

The local CLI saves paths in `~/.clipflow/assets.json`. It never moves or
deletes assets. Only register trusted folders intended for all your projects.
Missing custom directories do not fall back to defaults. Reset removes one
override. Changing a binding affects future lookups, including saved plans.
Use `shared:sfx/Hit.wav`, `shared:fonts/Caption.ttf` or
`shared:overlays/Smoke/Title.png` in the corresponding tools. Shared
overlays currently support PNG and ASS by explicit reference in
`preview_overlay` and `render_overlay`, plus ASS for project subtitles.
Project-relative paths and local search defaults are unchanged.

### Shared fonts

Put trusted TTF or OTF files directly in the configured fonts folder.
Keep licenses and other files outside this folder. FFmpeg scans the whole
directory, so links, subdirectories and non-font entries are rejected.
No system font installation is needed. Use `list_fonts` and pass a returned
`shared_files` reference such as `shared:fonts/Caption.otf` as the exact
typography font. Existing project paths and installed filenames keep their
meaning. In ASS, use the family name and check `preview_fonts` for substitution,
especially if several files share a family. Keep the same fonts for replay.

### MCP source catalog

By default MCP uses `.clipflow-library/catalog.sqlite3` in the workspace.
With `CLIPFLOW_DATA_DIR`, it uses `library/workspaces/<workspace hash>/catalog.sqlite3`
under the data root. An absolute `CLIPFLOW_LIBRARY_DIR` overrides the library
root. Use trusted local storage without redirected folders. The workspace
hash matches the cache namespace. An existing catalog stays in place.
To keep using it, pass its workspace path explicitly. Changing the root or
moving the workspace selects a separate database and can require reindexing.
For CLI commands with an optional catalog, run from the MCP workspace
root with the same environment to select the same database. The current
directory determines the workspace, even if the input video lives in a
subdirectory. Explicit `--catalog` and `step --in catalog=...` paths win.
Commands that require a catalog still require it. Batch databases stay
with their jobs.

### Cache locations

Set `CLIPFLOW_CACHE_DIR` to override `CLIPFLOW_DATA_DIR/cache`. For MCP use
a trusted absolute path without redirected directories. MCP stores analysis,
CLAP vectors, picture references and review reel references under
`workspaces/<hash of workspace path>/` in that directory. The CLI analysis
cache uses the root directly. Its clear command does not clear MCP subfolders.
With neither variable set, MCP keeps `.clipflow-cache/` in each workspace
and the CLI keeps its OS default. Changing roots starts a separate cache.
Catalog and job-specific caches remain with their owners.

## Editing through MCP

For a minimal MCP install with project rendering, use Python 3.10+ and
`uv sync --locked --extra mcp` in a fresh environment. PyAV is included
for frame decoding and output checks. Keep FFmpeg and FFprobe on PATH.
The `retiming` extra is retained for compatibility. Neural interpolation
and semantic search still require separate extras and model weights.

Choose audio extras in the same sync command. For example, in a fresh
environment use `uv sync --locked --extra mcp --extra whisper` to add
speech recognition without installing PyTorch. Include all extras you
want to keep when syncing an existing environment.

| Extra | Capability | Runtime |
|---|---|---|
| `whisper` | Speech recognition | faster-whisper and CTranslate2 |
| `demucs` | Dialogue separation | Demucs and PyTorch |
| `dialogue` | Recognition and separation | Both extras above |
| `bandit` | Source effects isolation | Bundled BandIt code and PyTorch |
| `clap` | Audio similarity for sound effects | Transformers and PyTorch |

These extras select packages. Model weights are separate. For text
embedding search keep using `semantic`.

With the current lock on Windows x64 (Python 3.12), features that need
PyTorch default to CPU. To select a build explicitly, choose one command
and include any other extras you want to keep in the environment.

```powershell
uv sync --locked --extra mcp --extra bandit --extra cpu
uv sync --locked --extra mcp --extra bandit --extra cuda
```

The Windows `cpu` and `cuda` extras install PyTorch even on their own.
Use `cuda` for the CUDA 12.8 build. Omit both for MCP or Whisper alone.
These options select PyTorch wheels through uv, do not set Whisper's
device and are mutually exclusive, so `uv sync --all-extras` fails.
Plain pip does not apply uv's index rules.

### Prepare cached model files

After installing the matching extra, use `clipflow models check whisper`
or `clipflow models check semantic` for an offline file check. Replace
`check` with `fetch` to request missing files from Hugging Face.
Both commands print JSON and exit zero only for nonempty expected files.
They do not verify hashes, run inference or change runtime download policies.

Whisper uses faster-whisper's default Turbo snapshot. Semantic search
uses the pinned MiniLM revision and respects `SENTENCE_TRANSFORMERS_HOME`.
Both reuse the existing Hub cache by default, independently of
`CLIPFLOW_MODELS_DIR`. A complete cache skips the network even for `fetch`.

For [CLAP sound search](docs/project-review-workflow.md#local-sound-search),
run `clipflow models check clap` or `clipflow models fetch clap` from the
workspace root with the same model settings as MCP. CLAP verifies SHA-256
for eight files. Fetch installs only into an absent target and leaves any
existing directory untouched. Use a fresh absolute `CLIPFLOW_CLAP_DIR` for
a separate installation if the configured snapshot is incomplete.

For [RIFE 4.6](docs/time-map-interpolation.md#local-setup), use
`clipflow models check rife` or `clipflow models fetch rife`. Fetch requests
only the compressed weights from the official ZIP and verifies SHA-256.
It keeps existing files and does not fall back to downloading the full ZIP.

For [Google FILM v1](docs/time-map-interpolation.md#local-setup), use
`clipflow models check film` or `clipflow models fetch film`. Fetch verifies
the Kaggle archive and converts it locally with NumPy. No TensorFlow
installation is needed. Existing files are preserved.

MCP exposes `check_model_weights(profile)` for offline verification and
`fetch_model_weights(profile)` for explicit preparation. Profiles are
`whisper`, `semantic`, `clap`, `rife` and `film`. A cache hit needs no prompt.
Before a missing download the server requests one confirmation through
MCP. Declining cancels the request. Clients without form support receive
a CLI command to run in the matching environment. Neither tool installs
Python packages. CLAP defaults to the MCP workspace. RIFE and FILM follow
the renderer's working directory. Use shared model settings to align them.

For catalog generation, also follow the local search setup below.
Configure your MCP client to launch the following stdio command
with the project environment active. Use an absolute path to the executable
if the client runs outside that environment.

~~~powershell
.\.venv\Scripts\clipflow-mcp.exe --workspace C:\Projects\ClipFlow
~~~

Keep media and outputs inside the workspace. ClipFlow sends model requests to
the connected agent. It needs no provider API keys or `.env` file. The agent
receives the requested context and scene cards.

For keyframes, masks, color and motion, see [editable animation through MCP](docs/animation-engine.md).
Start with `animation_catalog` and `animation_recipe`. Check host support with
`check_animation` before choosing an editable export or rendering a master.

Agent Cut is the default for both short edits and whole songs. The agent
chooses the shots and reviews the result. Use native playback when available
to assess movement and sound. Verify indexed shots with the frame tools.

1. Prepare new footage with `prepare_source`. Inspect `look_song`, `look_source`
   and `find_lines` as needed. Review each chosen shot with `look_shot`.
2. Build `plan_song` from observed moments. Use one chapter for a short edit
   or the song's chapter windows for a full track.
3. Call `try_cut` and `check_cut` for each chapter. Pass earlier chapter plans
   in `previous` to `try_cut`. Revise mismatches before rendering.
4. Call `apply_cut` with one plan or the ordered list of plans. Poll while
   rendering, then use `look_final` to review the finished edit and respond.

### Agent Cut settings and existing projects

- If you already have the video, `look_source(include_frames=False)` returns
  the shot list without overview images. Use `look_shot` for selected shots.
- `plan_song` keeps separate drafts for each video revision using the same
  song. Repeat `plan_song` for drafts saved in a shared `song-*/plan.json`
  or after replacing the video. Existing `.edit_plan.json` files are retained.
- For rapid cuts, set `"min_hold": 0.2` on a chapter to allow holds as short
  as 0.2 seconds. The default is 0.5 seconds. Adding moments keeps the
  chapter setting. Replacing the moments resets it unless supplied again.
- For three clips in a chapter starting at song second 5, pass
  `cut_times=[6.237, null]` to `try_cut` to fix the first cut and let the
  planner choose the second. At 30 fps the first cut falls on frame 37
  of the chapter preview, counting from zero.
- `try_cut` reports unvoiced speech for review. Pass `own_lines=true` to
  try adding whole lines automatically. Requested and planned dialogue
  still applies by default. Pass `lines=[]` with `own_lines=false` to
  skip both inherited lines and automatic additions.
- Repeat the same ordered plans and mix options when polling `apply_cut`.
  Changing the mix creates a separate render. Review it with `look_final`.

### Optional automated catalog jobs

| Previous workflow | Current entry point |
| --- | --- |
| `clipflow generate` for a short cut | `start_edit(videos=["source.mp4"], audio="music.wav", brief="Portrait", duration=20)` |
| Whole song or music longer than 40 seconds | `start_song_edit(video="source.mp4", audio="song.mp3", brief="Portrait")` |
| `generate-library --ai-fusion` | `start_batch` for a folder, or offline `generate-library --prepare-fusion` followed by `--fusion-response` |
| `audit-library-cut --ai-audit` | `prepare_cut_audit`, `get_cut_audit_request`, `get_cut_audit_card`, `submit_cut_audit_response` |

Poll `get_edit_status`. For each pending request use `get_model_request`, inspect
the evidence, then call `submit_model_response`. Use `max_model_requests` to
bound requests. For short edits use `render_edit` when the plan is ready.
Song jobs join chapters and render automatically. Batch jobs use their own
`get_batch_status`, `get_batch_model_request`, `get_batch_scene_card` and
`submit_batch_model_response` tools. Supply `model` only when the connected
agent's identity is known so cached answers can be reused correctly.

The primary supported agent is GPT-6.3 Astra. Claude Opus 5.5 and GPT-6.2 Sol
use the same editing tools with labelled image sheets. Native video review
depends on the client and access to the media. Song decisions come from
the connected agent. Older clients should remove the retired provider
options and refresh the MCP tool list.

### Sound libraries

Use `list_sfx_providers()` to inspect registered sources. Browse a local folder
with `search_sfx(folders=["sfxs"])` or use `rank_sfx(query="a deep whoosh")` for
hybrid CLAP and title ranking. The default folder is `sfxs`. Start background work with
`index_sfx(folders=["shared:sfx"])` or use the first ranking request. Check
`index_sfx(action="status", folders=["shared:sfx"])` for the same folders.
Results marked `partial` cover only published files. Use `refresh=true` on rank_sfx
after library changes. See [SFX retrieval and migration](docs/sfx.md).
Request online metadata explicitly with `search_openverse_sfx("whoosh")`.
Verify rights at the original listing.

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

### Combining titles and external effects

For a single ASS or PNG, `render_overlay(video, overlay)` produces a new MP4.
To keep the title separate, set `transparent=true` in the MCP request. Use
the returned `output` as a layer path. Keep the original finished video as
the base. For example, given a glow and a title in the workspace, call
`composite_layers` with these arguments.

```json
{
  "video": "edit.mp4",
  "layers": [
    {"path": "glow.mov", "opacity": 0.6},
    {"path": "letters.mov"}
  ]
}
```

Layers run from bottom to top. Use 8-bit SDR and silent QTRLE/ARGB MOVs
matching the base dimensions and every frame time. Export **straight alpha**
from the authoring tool. Premultiplied RGB can darken translucent edges
even when validation succeeds. Review `warnings` and pass the new MP4
`output` to `inspect_frames` at an active title and a gap. See the
[Text & Layers v1 guide](docs/text-and-layers-v1.md) for the full request
sequence, expected results and troubleshooting.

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
uv run --no-sync clipflow models fetch semantic
```

Editing then loads these weights offline. Restart a running MCP server after updating.

## Offline verification

The supported Python floor is 3.9. Check import, schema and planning contracts per
interpreter (it installs nothing):

```powershell
.\.venv\Scripts\python.exe scripts/check_python_support.py --python C:\path\to\py39\python.exe
```

For everyday changes, run the core checks. Use the complete suite before release.

```powershell
.\.venv\Scripts\python.exe -m pytest -q --capture=sys -m core
.\.venv\Scripts\python.exe -m pytest -q --capture=sys
```

Every test has one primary level. Use `-m unit` for focused logic and math,
`-m contract` for interfaces and schemas, `-m integration` for component interactions,
and `-m e2e` for complete workflows, process handoffs and reference renders.
`core` combines unit and contract tests with selected integration checks for
Agent Cut, speech sync, batching, storage and workspace boundaries. Run
`-m "not core"` for the remainder on the same revision. For rendering changes,
include the relevant renderer tests even if core passes. These groups describe
scope, not dependency isolation. Pytest imports modules before marker selection.

[Test levels](tests/conftest.py) come from the directory. Use a directory
argument to collect only that part of the suite. For example:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit
.\.venv\Scripts\python.exe -m pytest tests/contracts
.\.venv\Scripts\python.exe -m pytest tests/integration/dialogue
.\.venv\Scripts\python.exe -m pytest tests/e2e
```

Put unit and integration modules under a feature subdirectory. Keep data in
`tests/fixtures` and shared Python support in `tests/helpers`. Modules outside
the four level directories default to integration. An explicit level marker
overrides the directory. Add `pytestmark = pytest.mark.core` to a critical
integration module or `@pytest.mark.core` to one test. A marker selector
filters after collection, so use paths for the narrowest local run.

To omit the dedicated FFmpeg renderer module, run

```powershell
.\.venv\Scripts\python.exe -m pytest -q --capture=sys --ignore=tests/e2e/test_ffmpeg_renderer.py --basetemp=.pytest_cache/offline-suite
```

New code imports canonical feature modules (`clipflow.planning`, `scenes`, `music`,
`dialogue`, `rendering`) and shared `clipflow.contracts`; application and bootstrap own
cross-feature composition. `VideoAnalysisCache` remains the one facade exception.
Refactors keep schema JSON, prompt literals, cache keys, time axes and failure order.
