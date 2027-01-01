# ClipFlow extras, updates and fixes

For coding agents that already followed [AGENT_SETUP.md](AGENT_SETUP.md). Run the commands in the ClipFlow folder. Ask the user
before a download and tell them its size.

## Models

```sh
uv run --no-sync clipflow download-model NAME
```

| What the user wants | `NAME` | Download |
| --- | --- | --- |
| Change one object, or put text behind a person | `sam` | 214 MB |
| Smooth slow motion | `rife` or `film` | 11 or 69 MB |
| Split voice, music and effects | `bandit` | 139 MB |
| Pull vocals out of a song | `demucs` | 174 MB |
| Find their own sounds by description | `clap` | 621 MB |
| Upscale drawn, live action or badly compressed footage | `upscale_anime`, `upscale_general`, `upscale_realbasicvsr` | 1, 2 or 16 MB |
| Captions and spoken lines | `whisper`, after `uv sync --locked --extra whisper` | Large |

**Check:** it prints `"status": "present"`.

## Voices and stock media

The user adds their own ElevenLabs, Fish Audio, Gemini, Pixabay or Freesound key in Live under **Settings → Services**.
Openverse needs no key.

## Animated titles

HyperFrames needs [Node.js](https://nodejs.org/) 22.19 or newer. `TOOLS` is the full path of a new folder outside the footage.

```sh
npm install --prefix "TOOLS" hyperframes gsap
node "TOOLS/node_modules/hyperframes/bin/hyperframes.mjs" browser ensure
```

Save where both programs are, with forward slashes on Windows too. Then start a new agent session.

```sh
uv run --no-sync python -c "import sys; from clipflow.setup import settings; settings.save(*sys.argv[1:])" CLIPFLOW_NODE_EXE "/full/path/to/node"
uv run --no-sync python -c "import sys; from clipflow.setup import settings; settings.save(*sys.argv[1:])" CLIPFLOW_HYPERFRAMES_CLI "TOOLS/node_modules/hyperframes/bin/hyperframes.mjs"
```

## 3D scenes

Install [Blender](https://www.blender.org/download/). ClipFlow finds it on `PATH`, in Steam and in the macOS Applications folder.
Save any other place as `CLIPFLOW_BLENDER_EXE` with the command above.

**Check:** `uv run --no-sync clipflow doctor --workspace "VIDEO_FOLDER"` shows `"configured": true` for `hyperframes` or `blender`.

## Update

Ask the user to close Live and their agent sessions first. Add `--extra whisper` if they use captions.

```sh
git pull
uv sync --locked
```

## Fix a problem

Start with `uv run --no-sync clipflow doctor --workspace "VIDEO_FOLDER" --full`. It tests the models, the graphics card and the
output folder.

| Problem | What to do |
| --- | --- |
| The ClipFlow tools are missing, or it works in the wrong folder | Run `clipflow setup` for this folder again, then start a new session. Codex connects one folder at a time. |
| A downloaded model still shows `download` | Start a new session, since a running one keeps its old settings. |
| `No module named 'clipflow'` | Use the Python named in `CLAUDE.md`, `AGENTS.md` or `GEMINI.md`. |
| `clipflow` opens something else or fails | The desktop app may be first on `PATH`. Use `uv run --no-sync clipflow` in the ClipFlow folder. |
| A filter is missing on macOS | The plain `ffmpeg` formula lacks it. Install `ffmpeg-full` as in the setup guide. |
| A note from Live is missing | The user saves a note with **Enter**, then asks you to read it. |

The desktop app from [Releases](https://github.com/Moriae1337/ClipFlow/releases) has no Python for editing scripts. Use the setup
guide for a complete installation.
