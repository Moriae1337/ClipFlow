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
run this command from the checkout. It is the same on Windows, macOS and Linux.

~~~bash
uv run --no-sync clipflow-mcp --workspace path/to/Demo
~~~

ClipFlow exposes [15 editing workflows](docs/compact-mcp.md) by default.
Existing commands with `--compact` still work. The guide covers scene inspection, trial cuts,
voice and SFX comparisons, motion, graphics, review and export.

## Live preview

From your workspace, run `clipflow live` to open the local player: a Qt
window for Windows, macOS and Linux that plays sound.
From this checkout run `uv run --no-sync clipflow live`. Press Space to
toggle playback, Home to restart, End to pause at the last frame and Left
or Right to step one frame. Hold Shift for 5% of the clip, Ctrl for a second
or Alt for the previous or next known project cut.
F or a double-click on the picture fills the screen with it.
Press F1, H or the `?` button for every key. Ctrl+T keeps the window on top
while you edit. Close the window to stop.

The player also opens by itself when the agent names a new edit or finishes its first video,
unless one already shows this workspace. A window you close stays closed until the next new
edit. Turn this off in Settings, Editing, or set `CLIPFLOW_OPEN_LIVE` to `0`.

### Library and comparisons

Library (Ctrl+L) has three tabs:

- Media: the songs and every shot of the videos this edit works with, from all its versions and from videos the
  agent opened. A green square marks shots in the version on screen. Search by spoken line, time or file name.
- Visual: the [MCP VFX catalog](docs/vfx-discovery.md), overlays and saved scenes, looping on a short clip.
  New publications appear while the panel is open. Python effects play their saved demo without importing the script.
- Audio: sounds and sound recipes with waveforms.

Visual and Audio list name matches first, then put the closest by meaning in front, ranked with the agent's own
models. They run on the processor in a separate process that ends when Library closes. Search in English.
"Attach to note at F120" hangs the item on a note at the frame you stopped at, so the agent gets it with your other notes. The
Library button beside the comment adds more; click an attached name to remove it. To attach only a part of a shot,
song or sound, set its start and end with [ and ] or the buttons beside the position bar.
The seek bar shows how loud the version is, gray while muted, with small ticks at the known cuts.
In changes (D), click a search to see what the agent found and what the next version used.

The player can also compare versions on one screen. C opens the previous
version beside the current one and Shift+C adds more, up to four in a 2x2 grid.
All pictures show the same moment: paused, each decodes its exact frame;
playing, each follows the main one within a couple of frames. A shorter
version shows its last frame marked "ended". Zoom and pan are shared. The
green frame marks the focused picture, whose sound plays and which Tab, notes
and keys act on; click a picture or press 1-4 to focus it. W turns two
pictures into a wipe split by a line you drag. Click a picture's V tag to
change, add or close versions.

### Review and notes

Use `clipflow live video.mp4` to start at V00 without an agent. Ctrl+O and
dropping a file into the player also open a local video. Live copies compatible
H.264 MP4s and uses FFmpeg for a playback copy of other supported video
(MP4, M4V, MOV, MKV, WebM and AVI). The original stays untouched.
Reopen the same unchanged file in the same workspace to return to its notes.

Ctrl+S or the arrow icon at the top saves an exact copy of the version on screen where you choose.

The size and frame rate below the picture belong to the version on screen. Click
them to choose others for the next one; `Video size` and `Frames per second` in
Settings, Editing are the same choice and also take a typed value. The render
applies the choice itself, even when the agent passes an older plan:

- A size of the same shape scales the picture and its effects.
- Another frame rate moves effects, transitions and markers so they keep their
  moments. Footage is not smoothed, and videos the agent rendered earlier only
  repeat or drop frames.
- Another shape, such as vertical, becomes a note for the agent, because every
  shot needs new framing.
- Layers and video maps fit one size and rate, so the agent is told to render
  them again.

Finished versions stay as they are, and the choice holds for this edit until you
pick or name another.

An imported movie is a flattened starting point. Source clips and editable
effects require the original project files.

Use `clipflow live --project path/to/workspace` to open its `output/live`
history. If that directory is absent, completed project previews under
`output/mcp` can seed it. Use a separate workspace per edit. A new
`--begin` session hides earlier versions and notes. Use the same workspace
for MCP to receive live events and automatic preview publications.

| Key | Player action |
| --- | --- |
| M | Pause and enter a required comment. Enter saves and Esc cancels. Draw on the picture with the mouse to point at a place, or pick the arrow to show a direction; the dot opens a palette with every colour. Ctrl+Z takes back the last stroke or typing, and clicking the lit tool again lets you move a zoomed picture. |
| [ and ] | Set inclusive In and Out frames. M now comments on the range. Esc clears it. |
| K | Show or hide cut markers (hidden by default). |
| Shift + K | Switch between all cuts (including estimates) and exact cuts only. |
| L | Toggle loop playback over the marked range. |
| Shift + comma (,) / Shift + period (.) | Slow down or speed up playback. Close Help first. The button next to the volume also offers 0.25x, 0.5x, 1x, 1.5x and 2x. Compared versions keep the same speed. The video file does not change, and Live opens at 1x again. |
| N | Show notes, view replies, resolve or reopen. `original` goes to the version and frame of the note; `compare` puts that version beside the newest one at the same moment. |
| Up / Down | Previous or next note on the current cut, including suggested matches. |
| Tab / Shift+Tab | Next / previous version, round, at the same elapsed time. |
| C / Shift+C / W | Compare versions side by side, add a version, or wipe between two. |
| D | Changes: every version in order, newest at the bottom, with its description. The version on screen lists what changed since the previous one and marks it on the seek bar; click another version to open it. Under each version a folded line counts the agent actions that led to it, their time and failures; click it to see them. ClipFlow computes the list from the project plan saved with each published version, or compares the pictures when there is none. Below it, in another colour, the agent's own workflow notes say why it made the version and what it checked. Your notes that the agent answered in this version come first, with its status and reply. |
| R | Replay the agent's decisions in order across versions: each version's description, then its journaled steps. ← → move between decisions; the player opens each decision's version at the first time the agent names, and named times are links. |
| Ctrl+P | Projects: find, open, rename or delete any edit. |
| Ctrl+, | Settings: Models to download, Services (Blender, HyperFrames, online sources and API keys) and General folders, Agent Memory and the agent. |
| Ctrl+L | Library: this edit's shots and song, effects, transitions, overlays, saved scenes and sounds. |
| F or F11, double-click | Full screen: only the picture. A zoomed picture is fitted first. Move the pointer to the bottom for the controls. F or Esc leaves, and so does opening a note or a panel. |
| Ctrl+T | Keep the player on top of other windows; press again to release. |

Frame numbers start at zero. Paused stepping uses decoded video timestamps,
including variable frame rates. Playback and loop timing depend on the system's
media scheduling. A temporary preview can also appear in the version list.
Known cut positions come from matching ClipFlow project plans.

Projects (Ctrl+P) lists every edit once, with its picture, versions and notes: the
open one first, then those where the agent works or waits for your check, then the newest. "To check" counts notes the agent answered and you have not resolved. The side shows the last version's description and the newest of those notes with the agent's replies.
Rename an edit there, show its files, or delete it. Deleting asks first, then moves
the edit's versions to the Recycle Bin (Trash on macOS and Linux) and erases its notes
and history. Choose `Project only`, or `Project and working files` to also move its audio,
trials and renders from `output/mcp`. Only files made during the edit's recorded agent
calls count, and files another edit uses stay. An edit with its own `output/<name>` folder
offers the whole folder instead. Otherwise your footage and videos in `output/final` stay.
The edit on screen and one the agent is working on cannot be
deleted. Starting a
new edit or opening a video keeps the current one in the list. The agent still
publishes only into its own workspace.

In Projects, opening a saved edit by double-click, Enter or the Open button
makes it the destination for new versions in its workspace. While the agent works
in another edit there (its last call was under five minutes ago), the player only
shows the saved one. Use `go to the agent` to return, or `continue here` to send
the next versions to the edit on screen.

A workspace keeps everything it makes in four places:

| Folder | What is inside |
| --- | --- |
| `output/live` | Every version you see in the player, with notes. Keep it. |
| `output/final` | Finished videos from `export_edit.deliver`. Keep it. |
| `output/work/<edit>` | The agent's own scripts, stills and trials for one edit. |
| `output/mcp` | ClipFlow's runs: plans, audio and renders that later edits build on. |

Edits made earlier in other `output/<name>` folders stay listed too.

Settings live in `~/.clipflow/settings.json` (or the file named by
`CLIPFLOW_SETTINGS`). `clipflow` and `clipflow-mcp` read it at startup and fill
only `CLIPFLOW_*` variables that are not already set, so the environment and
an agent's MCP configuration still win. Restart the agent after a change.

Settings shows what most people change. `Change location` on a working program
opens its path; a model shows its path only when it is missing. The rest is set in the file by name:
`CLIPFLOW_LIBRARY_DIR`, `CLIPFLOW_CACHE_DIR` and `CLIPFLOW_MODELS_DIR` move one
folder out of the global folder, and `CLIPFLOW_SAM_CACHE` set to `0` stops
reusing masks. A broken folder still shows up in Settings.

A new edit takes its size and frame rate from the footage that fills most of it,
at most 1920×1080 and 60 fps. What you ask for in the chat wins.

`Editing` holds the size and frame rate of the edit on screen, plus two defaults: export
quality (CRF, picked or typed) and how many times the agent improves its draft,
twice unless you change it. The defaults apply at once, without restarting the
agent, and only where the agent leaves the field out: a request in the chat
wins, and saved projects keep their own quality.

`Remove` on a model says what stops working, how much space it frees and where
the files are, then deletes only that model. Whisper, Demucs and MiniLM live in
caches that other programs may share. A model folder you chose yourself keeps
its files; ClipFlow only stops using it.

API keys (Pixabay, ElevenLabs, Gemini, Fish Audio, Freesound) saved under Services go to
the system credential store through `keyring`: Windows Credential Manager,
macOS Keychain or the Linux Secret Service. Without one, such as on a server
or in Docker, they go to `secrets.json` beside the settings file, readable
only by you, and the tab says so. They never go into `settings.json`, and the
tab shows only the last four characters. MCP reloads saved keys on the next online request.
An explicit environment variable wins. Check visibility with `project_context(guide_for="services")`.

Run `clipflow live --check` to list what the player needs. PySide6, PyAV,
OpenCV and NumPy are required; FFmpeg is needed for formats other than H.264
MP4. The player refuses to start without a required part and names the fix.

Notes live in `output/live/.feedback.sqlite3`. An agent sees open notes
through [review workflow](docs/codex-edit-workflow.md#live-comments).
Offline notes do not launch a model. The original revision remains attached
when a later edit moves or removes a shot. Source matches are suggestions.

To send notes to Codex, Claude Code or another MCP agent:

1. Connect the agent to `clipflow-mcp --workspace <project> --compact`.
2. Write notes in the player (M), then ask the agent to check Live comments.
   Notes reach the agent only through its own `review_edit` calls. Each workflow
   result includes open notes; `op=feedback` lists them on request, with the
   clean frame and your drawing on it when a note has one. No hook or prompt
   carries note text.
3. The agent publishes a fix and replies with `addressed`, `needs_review` or
   `in_progress`. In the Qt player, D lists the answered note at the top of the
   new version's changes. You resolve or reopen it in the note list (N).

The green line shows playback. The agent's work never moves the picture: `latest` opens each new version, and R replays what changed.

Use `clipflow live --begin "First cut" --phrase "Let's make them rewind."` to start
a fresh session that hides previous renders, with a title and a short encouraging
line under the picture, without opening a window. The first ClipFlow reply asks the agent for both. From a second
terminal, `clipflow live --status "Checking dialogue"` updates the public task without
moving the playhead. With a phrase shown, the task is in that line's tooltip.

Open the player in the same workspace as the compact MCP server.
Restart an older server and window once after upgrading. On Windows, all 14
tools report their actual calls automatically while the window shows that
`output/live`. The local
`.activity.json` keeps 64 events with operation, call ID, timing, outcome
and optional revision IDs. It excludes tool payloads, raw errors and prompts.
This requires no model calls, tool arguments or extra MCP response content.

The agent actions in the changes tab (D) are lasting. Every ClipFlow tool call is kept in
`.journal.sqlite3` in the project's `output/live`, also while no player is open
(up to 5000 calls). A call whose files lie in `output/<project>` goes to that
project. A line holds the action, file name, search words, times, the agent's
short review note and the error of a failed call. Plans, prompts and results are
not kept, and nothing leaves the computer. Commands an agent runs outside
ClipFlow, such as its own scripts, are not visible here; the versions they
publish are.

The server snapshots completed MP4 cuts, composition previews and full MP4
renders automatically. Source preparation and cut workers report completion
even if the client has yet to poll for the result. Repeated reports reuse the
same snapshot. Copies take local disk space and remain after closing Live.
The player watches the folder for changes. Closing the last window stops
automatic publication.

The agent's record is not drawn in the player. It follows timecoded operations on a published MP4 or its
unchanged original. Examples include the last sampled frame, comparison baseline, audio range
start, color sample and segmentation seed with box center. Comparison records
can include the supplied focus and intent. Actions without a matching video
clock update the status only. For scripts outside MCP, optional manual cues
still work on the latest revision.

```bash
clipflow live --at 3.25 --point 0.48 0.52 --note "Check the hand silhouette against the light."
```

Use seconds and optional normalized x/y from the top left. The local
marker file retains the latest event and up to 31 preceding events from the
last five seconds of activity.

For external renders, run
`clipflow live --publish path/to/draft.mp4 --why "What changed, where and why"`. This snapshots the file into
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
installed weights. For example, in PowerShell and in a macOS or Linux shell:

~~~powershell
$env:CLIPFLOW_DATA_DIR = 'C:\ClipFlow'
~~~

~~~bash
export CLIPFLOW_DATA_DIR="$HOME/ClipFlow"
~~~

BandIt uses `models/bandit/` under that root, RIFE and FILM use
`models/interpolation/`, SAM uses `models/segmentation/`, and CLAP uses `models/clap/`.
`CLIPFLOW_MODELS_DIR` overrides the entire `models/` directory.
`CLIPFLOW_BANDIT_DIR`, `CLIPFLOW_VFI_DIR`, `CLIPFLOW_SAM_DIR` and `CLIPFLOW_CLAP_DIR` take
priority for their respective models. An unset or empty data root preserves
previous defaults. Workspace and output paths stay unchanged. No files are moved or downloaded.

### Agent Memory

The agent can remember up to 20 short rules about what you like in every edit.
They live in `memory.md` inside the `CLIPFLOW_DATA_DIR` folder, so all projects
share them. The first ClipFlow reply of a session shows them to the agent. Your current
request comes first, then a chosen style, then these rules. A rule holds up to 200
characters. Settings warns if the agent gets only a part of a longer list or rule.

After an edit the agent may propose a rule and saves it only when you agree. If
you ask for something a rule contradicts, it follows you and then asks whether to
change the rule. Say "remember this" or "forget the rule about color" at any time.
Settings in the Live player (Ctrl+,) shows the rules, opens the file and turns
memory on or off. You can also edit or delete the file yourself. Setting the
variable `CLIPFLOW_MEMORY` to `0` turns memory off for one run, for example when
comparing two tests, and wins over Settings.

### Project instructions

On its first start in a media project ClipFlow adds its skills to `.agents/skills` and
`.claude/skills`, and [the editor instructions](templates/editor/AGENTS.md) as `AGENTS.md`
if the project has none. Start a new agent session afterwards so it reads them. Later
starts update these files but keep any you changed or deleted. `CLIPFLOW_SKILLS=0` turns
this off. Source checkouts and installed wheels both include the skills.
For custom effects or slow renders, open [clipflow-performance](.agents/skills/clipflow-performance/SKILL.md)
or call `project_context(guide_for="docs", action="performance")` over MCP.
Point ClipFlow MCP at the same directory with
`clipflow-mcp --workspace PATH`. Each server serves one project; start another
process for another project. Use the same `CLIPFLOW_DATA_DIR` to share installed
models. Media and outputs remain project-local.

### Shared asset directories

With `CLIPFLOW_DATA_DIR` set, shared assets
live in `sfxs/`, `overlays/` and `assets/` below that folder. Settings
show this global folder only while it is not set or missing.
Use `shared:sfx/Hit.wav` or `shared:overlays/Smoke/Title.png` in the
corresponding tools.

Search, imports and saved sounds or overlays use this shared library. To add
your own files for the current work, choose any existing folder in Settings,
General, Library, Project folder. It is searched first, then the shared library,
and new sounds and overlays are saved there. ClipFlow never creates it. A
running agent follows the change. References look like `project:1a2b3c4d/Hit.wav`
and keep working after you choose another folder. Sounds are read from the
folder at render time, so keep it; used overlays are copied into the workspace.
Folders named `sfxs`, `overlays` or `assets` in a workspace are no longer
searched on their own, but explicit paths into them still work.

### MCP source catalog

By default MCP uses `.clipflow-library/catalog.sqlite3` in the workspace.
With `CLIPFLOW_DATA_DIR`, all workspaces share `library/catalog.sqlite3` under
the data root. An absolute `CLIPFLOW_LIBRARY_DIR` overrides the library root.
Use trusted local storage without redirected folders. Videos are recognized by
content, so moving or copying one keeps its analysis. Analyses from the earlier
`library/workspaces/<workspace hash>` catalogs are copied when their video is
prepared again; those folders are only read. Changing the library root selects a
separate database and can require reindexing.

### Cache locations

Set `CLIPFLOW_CACHE_DIR` to override `CLIPFLOW_DATA_DIR/cache`. For MCP use
a trusted absolute path without redirected directories. MCP stores analysis,
CLAP vectors, picture references and review reel references under
`workspaces/<hash of workspace path>/` in that directory. With neither variable set, MCP keeps `.clipflow-cache/` in each workspace. Changing roots starts a separate cache.
Catalog and job-specific caches remain with their owners.

## Editing through MCP

Install with Python 3.10+ and `uv sync --locked`. This one install
includes the MCP server, the Live player (PySide6) and PyAV for frame
decoding. Keep FFmpeg and FFprobe on PATH. Local models run
with ONNX Runtime; download them in the Live player's Settings.

| System | Needs | FFmpeg | Differences |
|---|---|---|---|
| Windows 10 or 11, x64 | | [gyan.dev build](https://www.gyan.dev/ffmpeg/builds/) with `bin` on PATH | |
| Linux, x64 | glibc 2.34 or newer, such as Ubuntu 22.04 | `sudo apt install ffmpeg` | No system voice for narration |
| macOS 14 or newer, Apple silicon | | `brew install ffmpeg` | No system voice and no CUDA |

An Intel Mac installs ClipFlow without the extras that need PyTorch, which has no build for it.
Narration through ElevenLabs, Gemini, Fish Audio or your own WAV files works on every system.

Choose audio extras in the same sync command. For example, in a fresh
environment use `uv sync --locked --extra whisper` to add
speech recognition without installing PyTorch. Include all extras you
want to keep when syncing an existing environment.

| Extra | Capability | Runtime |
|---|---|---|
| `whisper` | Speech recognition | faster-whisper and CTranslate2 |
| `demucs` | Dialogue separation | Demucs and PyTorch |
| `dialogue` | Recognition and separation | Both extras above |
| `bandit` | Source effects isolation | Bundled BandIt code and PyTorch |
| `clap` | Audio similarity for sound effects | Transformers and PyTorch |
| `pytorch` | All of the above except `whisper`, [not needed for local models](docs/onnx.md) | PyTorch |

These extras select packages. Model weights are separate. For text
embedding search keep using `semantic`.

To select a PyTorch build explicitly, choose one command
and include any other extras you want to keep in the environment. Without
one, Windows and macOS get a processor build and Linux gets a CUDA one.

```bash
uv sync --locked --extra bandit --extra cpu
uv sync --locked --extra bandit --extra cuda
```

The `cpu` and `cuda` extras install PyTorch even on their own.
Use `cuda` for the CUDA 12.8 build on Windows or Linux; on a Mac use `cpu`. Omit both for MCP or Whisper alone.
These options select PyTorch wheels through uv, do not set Whisper's
device and are mutually exclusive, so `uv sync --all-extras` fails.
Plain pip does not apply uv's index rules.

### Claude Code

Run this once in the folder you edit in, with your own paths:

```bash
claude mcp add clipflow --env CLIPFLOW_SCOPED_INSPECTION=1 -- C:/Projects/ClipFlow/.venv/Scripts/clipflow-mcp.exe --workspace C:/Projects/ClipFlow --compact
```

Start Claude Code there again and check `/mcp`. Claude Code reads `AGENTS.md` when the folder has no
`CLAUDE.md`. Its skills in `.claude/skills` point to the shared ones in `.agents/skills`, except the sound skill, which has its own text for Claude, so for
another media folder copy both.

Claude cannot hear. ClipFlow gives it levels and quiet intervals instead of sound, and the review says
`measured, not heard`. Listen to the result yourself. Two optional hooks repeat the steps after a long
conversation is shortened and continue an unfinished review: see [hooks for Claude Code](docs/codex-edit-workflow.md#claude-code).

### Shorter context in Codex

Codex compacts a conversation near 244,000 tokens by default. A full edit usually ends below
that and pays for rereading its whole history at every step. Put this line at the top of
`.codex/config.toml` in the folder you open in Codex, and trust that folder:

```toml
model_auto_compact_token_limit = 100000
```

One edit measured with a limit of 110,000 saved about 15 of 120 credits. Replaying four recorded
edits put 100,000 slightly ahead. After a compaction the next
ClipFlow reply repeats the main steps and your Agent Memory rules. Remove the line to undo it.

### Prepare cached model files

Open the Live player's Settings (Ctrl+,) to see which models are present and
press Download for a missing one. Downloads run in a separate process, show
their progress and continue if the window closes. Agents and scripts can run
the same download with `python -m clipflow.setup.models PROFILE`
(for example `whisper`, `semantic`, `clap`, `rife` or `film`).

Whisper uses faster-whisper's default Turbo snapshot. Semantic search
uses the pinned MiniLM revision and respects `SENTENCE_TRANSFORMERS_HOME`.
Both reuse the existing Hub cache by default, independently of
`CLIPFLOW_MODELS_DIR`. A complete cache skips the network. CLAP verifies
SHA-256 for eight files, RIFE 4.6 downloads only the compressed weights from
the official ZIP and Google FILM v1 is converted locally with NumPy, without
TensorFlow. Existing files are kept.

Configure your MCP client to launch the following stdio command
with the project environment active. Use an absolute path to the executable
if the client runs outside that environment.

~~~text
Windows:       C:\Projects\ClipFlow\.venv\Scripts\clipflow-mcp.exe --workspace C:\Projects\ClipFlow
macOS, Linux:  /path/to/ClipFlow/.venv/bin/clipflow-mcp --workspace /path/to/ClipFlow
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

The primary supported agent is GPT-6.3 Astra. Claude Opus 5.5 and GPT-6.2 Sol
use the same editing tools with labelled image sheets. Native video review
depends on the client and access to the media. Song decisions come from
the connected agent. Older clients should remove the retired provider
options and refresh the MCP tool list.

### Sound libraries

Use `list_sfx_providers()` to inspect registered sources. Browse a local folder
with `search_sfx(folders=["shared:sfx/Hits"])` or use `rank_sfx(query="a deep whoosh")` for
hybrid CLAP and title ranking. By default they search the project folder and then the shared library; either may be missing. Start background work with
`index_sfx(folders=["shared:sfx"])` or use the first ranking request. Check
`index_sfx(action="status", folders=["shared:sfx"])` for the same folders.
Results marked `partial` cover only published files. Use `refresh=true` on rank_sfx
after library changes. See [SFX retrieval and migration](docs/sfx.md).
Request online metadata explicitly with `search_openverse_sfx("whoosh")`.
Verify rights at the original listing.

Freesound also works once its key is added in Settings, Services.

### Combining titles and external effects

For agent-created [Blender](docs/blender.md) and HyperFrames scenes, ClipFlow asks
before running scripts by default. **Live → Settings → General → Graphics trust → Allow
for all projects** allows MCP previews and renders, inspecting and editing copies
of `.blend` files, and Blender Live sessions (including CLI batches) across this profile.
Scripts can access files and the network with your permissions. See
[graphics trust and revocation](docs/hyperframes.md#graphics-trust).

Render titles with [HyperFrames](docs/hyperframes.md). Keep the original finished
video as the base. For example, given a glow and a title in the workspace, call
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
`output` to `inspect_frames` at an active title and a gap.

## Local search setup

Local description search uses a pinned text encoder. Install the semantic extra
and download its weights once (public model weights, not source footage):

```bash
uv sync --extra semantic
uv run --no-sync python -m clipflow.setup.models semantic
```

Editing then loads these weights offline. Restart a running MCP server after updating.

## Offline verification

The supported Python floor is 3.10.

For everyday changes, run the core checks. Use the complete suite before release.

```bash
uv run --no-sync python -m pytest -q --capture=sys -m core
uv run --no-sync python -m pytest -q --capture=sys
```

Every test has one primary level. Use `-m unit` for focused logic and math,
`-m contract` for interfaces and schemas, `-m integration` for component interactions,
and `-m e2e` for complete workflows, process handoffs and reference renders.
`core` combines unit and contract tests with selected integration checks for
Agent Cut, speech sync, storage and workspace boundaries. Run
`-m "not core"` for the remainder on the same revision. For rendering changes,
include the relevant renderer tests even if core passes. These groups describe
scope, not dependency isolation. Pytest imports modules before marker selection.

[Test levels](tests/conftest.py) come from the directory. Use a directory
argument to collect only that part of the suite. For example:

```bash
uv run --no-sync python -m pytest tests/unit
uv run --no-sync python -m pytest tests/contracts
uv run --no-sync python -m pytest tests/integration/dialogue
uv run --no-sync python -m pytest tests/e2e
```

Put unit and integration modules under a feature subdirectory. Keep data in
`tests/fixtures` and shared Python support in `tests/helpers`. Modules outside
the four level directories default to integration. An explicit level marker
overrides the directory. Add `pytestmark = pytest.mark.core` to a critical
integration module or `@pytest.mark.core` to one test. A marker selector
filters after collection, so use paths for the narrowest local run.

To omit the dedicated FFmpeg renderer module, run

```bash
uv run --no-sync python -m pytest -q --capture=sys --ignore=tests/e2e/test_ffmpeg_renderer.py --basetemp=.pytest_cache/offline-suite
```

### Automatic checks

Every push to `main` and every pull request runs [the CI workflow](.github/workflows/ci.yml): a search for
secrets in the files and the whole history, lint, types for Windows, Linux and macOS, a check of the
workflows, a package build, and the complete suite on Windows and Linux. [The weekly one](.github/workflows/weekly.yml)
looks for known vulnerabilities in `uv.lock` and runs the suite on Python 3.10 and on macOS.

To run the fast checks before each commit, install the hook once:

```bash
uvx pre-commit install
```

If the secret search stops a commit, remove the key and replace it at its service. Add an exception to
[.gitleaks.toml](.gitleaks.toml) only for a value that is not a secret, naming its exact file.

Code is grouped into eight folders. [The map](clipflow/README.md) says what each one holds, how an
edit runs through them and where to change what. From low to high layers: `core`, `source`, `picture`,
`sound`, `editing`, `setup`, `live`, `agent`. The test below lists the exact order inside them.

A package imports only packages below it. Import the module that defines a name.
`clipflow.moved` keeps former
module names working for saved Python effects and installed launchers; do not use them in the library.
`tests/contracts/test_feature_architecture.py` checks these boundaries, a 1500-line module
limit and that every module is reachable from an entry point.
Refactors keep schema JSON, prompt literals, cache keys, time axes and failure order.
