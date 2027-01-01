# Set up ClipFlow for the user

You are a coding agent. The user wants to edit video with ClipFlow in the folder where they started you.
Follow the steps in order and run each check before moving on.

- Talk to the user in plain words. They may be a video editor who has never used a terminal.
- Ask before you install a program, download a model or change their agent's configuration.
- Never ask for API keys in chat. The user adds them in Live under **Settings → Services**.
- Leave their footage where it is and never change it.

These names stand for full paths in the commands below.

| Name | Meaning | Example |
| --- | --- | --- |
| `CLIPFLOW` | Where ClipFlow lives, shared by all video projects | `C:\Users\me\ClipFlow`, `/Users/me/ClipFlow` |
| `PROJECT` | The user's folder with footage, outside `CLIPFLOW` | `D:\Videos\my-video` |
| `PYTHON` | ClipFlow's own Python | Windows `CLIPFLOW\.venv\Scripts\python.exe`, otherwise `CLIPFLOW/.venv/bin/python` |
| `SERVER` | The MCP server | Windows `CLIPFLOW\.venv\Scripts\clipflow-mcp.exe`, otherwise `CLIPFLOW/.venv/bin/clipflow-mcp` |

If `CLIPFLOW` already exists, skip to step 3.

## 1. Check the programs

ClipFlow needs Git, [uv](https://docs.astral.sh/uv/) and FFmpeg with `ffprobe`. uv installs Python if it is missing.
Allow about 1 GB of disk space.

```sh
git --version
uv --version
ffmpeg -version
ffprobe -version
```

Install only what is missing.

| System | Commands |
| --- | --- |
| Windows | `winget install Git.Git`, `winget install astral-sh.uv`, `winget install Gyan.FFmpeg` |
| macOS | `brew install git uv ffmpeg-full`, then add `$(brew --prefix ffmpeg-full)/bin` to the front of `PATH` in `~/.zshrc`. The plain `ffmpeg` formula lacks filters that ClipFlow needs. |
| Ubuntu, Debian | `sudo apt install git ffmpeg curl`, then `curl -LsSf https://astral.sh/uv/install.sh \| sh` |

A new program is often missing from `PATH` until a new terminal opens. If it still isn't found, ask the user to restart
you in the same folder and continue from here.

## 2. Install ClipFlow

Use the user's home folder unless they prefer another place. Keep the folder afterwards because the server runs from it.

```sh
git clone https://github.com/Moriae1337/ClipFlow.git CLIPFLOW
cd CLIPFLOW
uv sync --locked
uv run --no-sync clipflow live --check
```

**Check:** every line of the last command says `ok`.

Choose one folder for models and the Library, so every video project can use them. Skip this if `clipflow doctor` from
step 3 already finds the user's models. `DATA` is a full path such as `C:/Users/me/ClipFlowData`. Create the folder first.

```sh
"PYTHON" -c "import sys; from clipflow.setup import settings; settings.save(sys.argv[1], sys.argv[2])" CLIPFLOW_DATA_DIR "DATA"
```

In PowerShell put `&` before a command that starts with a quoted path.

## 3. Prepare the video folder

Run this from `CLIPFLOW`. It starts the server once, which adds the editing skills, `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`
and `INDEX.md` to `PROJECT`. Files the user already has stay as they are.

```sh
uv run --no-sync clipflow doctor --workspace "PROJECT"
```

**Check:** the report ends with `"ok": true`.

Then tell future sessions which Python to use. Append this line to the file your client reads: `CLAUDE.md` for Claude Code,
`GEMINI.md` for Gemini or `AGENTS.md` for Codex. Write the real path.

```md
Run ClipFlow scripts from this folder with `PYTHON`. Other Python installations do not have `clipflow`.
```

## 4. Connect the server

Run the command for your client **inside `PROJECT`**. The quotes around `--` are for PowerShell and harmless elsewhere.

**Claude Code**, in a terminal or in the Code tab of the Claude desktop app

```sh
claude mcp add clipflow "--" "SERVER" --workspace "PROJECT"
```

Without the `claude` command, create `.mcp.json` in `PROJECT` with the JSON below. Claude Code asks the user to approve it.

**Codex**

```sh
codex mcp add clipflow "--" "SERVER" --workspace "PROJECT"
```

Codex keeps one `clipflow` entry for all projects. Run this again when the user starts another video.

**Gemini CLI** reads `.gemini/settings.json` in `PROJECT` and **Antigravity** reads `.agents/mcp_config.json`.
Merge this entry into the file. Forward slashes work on Windows too.

```json
{
  "mcpServers": {
    "clipflow": {
      "command": "SERVER",
      "args": ["--workspace", "PROJECT"]
    }
  }
}
```

## 5. Make a test video

Save this as `output/work/setup-check/check.py` in `PROJECT`.

```python
import numpy as np

import clipflow as cf


def draw(n):
    frame = np.zeros((360, 640, 3), np.uint8)
    frame[130:230, 40 + n * 18:140 + n * 18] = (120, 230, 140)
    return cf.fx.glow(frame)


if __name__ == "__main__":
    print(cf.Edit(fps=24).render(draw, frames=24, output="output/work/setup-check/check.mp4"))
```

Run it from `PROJECT` with ClipFlow's Python.

```sh
"PYTHON" output/work/setup-check/check.py
```

**Check:** it reports 24 frames and the video exists. Delete the `setup-check` folder you just made.

## 6. Hand over

The ClipFlow tools appear only in a **new session**. Ask the user to start one in `PROJECT`. Suggest a first request that
names their own files, such as:

> Use ClipFlow to turn clip1.mp4 and clip2.mp4 into a 10 second teaser with music.mp3. Show it in Live.

In the new session the tools are `edit_visuals`, `prepare_audio`, `search_online` and `review_edit`.
Read `INDEX.md` in `PROJECT` before the first edit.

## Extras

Add an extra when the user's request needs it, and tell them its size first. They can also click **Download** in Live under
**Settings → Models**. Run the commands from `CLIPFLOW`.

```sh
uv run --no-sync clipflow download-model NAME
```

| What the user wants | `NAME` | Download |
| --- | --- | --- |
| Change one object, or put text behind a person | `sam` | 214 MB |
| Smooth slow motion | `rife` or `film` | 11 MB or 69 MB |
| Split voice, music and effects | `bandit` | 139 MB |
| Pull vocals out of a song | `demucs` | 174 MB |
| Find their own sounds by description | `clap` | 621 MB |
| Upscale drawn footage, live action or badly compressed video | `upscale_anime`, `upscale_general`, `upscale_realbasicvsr` | 1, 2 or 16 MB |
| Captions and finding spoken lines | Run `uv sync --locked --extra whisper`, then download `whisper` | Large |

**Check:** the command prints `"status": "present"`.

**3D scenes** need [Blender](https://www.blender.org/download/). ClipFlow finds the Steam version, one in the macOS
Applications folder and one on `PATH`. For any other place save its path as `CLIPFLOW_BLENDER_EXE`, as shown below.

**Animated titles** need HyperFrames and [Node.js](https://nodejs.org/) 22.19 or newer. Check it with `node --version`. `TOOLS` is a folder such as `~/.clipflow/tools/hyperframes`.

```sh
npm install --prefix "TOOLS" hyperframes gsap
node "TOOLS/node_modules/hyperframes/bin/hyperframes.mjs" browser ensure
```

The second command downloads the browser that renders titles, unless the computer already has one.

Save the full paths of Node.js and HyperFrames with `PYTHON`. Use forward slashes on Windows too.

```sh
"PYTHON" -c "import sys; from clipflow.setup import settings; settings.save(sys.argv[1], sys.argv[2])" CLIPFLOW_NODE_EXE "/full/path/to/node"
"PYTHON" -c "import sys; from clipflow.setup import settings; settings.save(sys.argv[1], sys.argv[2])" CLIPFLOW_HYPERFRAMES_CLI "TOOLS/node_modules/hyperframes/bin/hyperframes.mjs"
```

**Check:** `clipflow doctor` shows `"configured": true` for `hyperframes` or `blender` and gives the command that starts it.
Restart the agent session so the server reads the new settings.

**Voice-over, stock footage and stock sounds** use ElevenLabs, Fish Audio, Gemini, Pixabay or Freesound. The user adds their own
key in Live. Openverse needs no key.

## Another video

ClipFlow is already installed, so repeat steps 3, 4 and 6 in the new folder.

## Update

Ask the user to close Live and their agent sessions, then run this in `CLIPFLOW`. Add `--extra whisper` if they use captions.

```sh
git pull
uv sync --locked
```

## Fix a problem

Run `uv run --no-sync clipflow doctor --workspace "PROJECT" --full` from `CLIPFLOW` first. It tests the models, the graphics card
and the output folder.

| Problem | What to do |
| --- | --- |
| `uv` or `ffmpeg` is not found | Open a new terminal. On macOS check the `PATH` line from step 1. |
| The ClipFlow tools are missing | Check for full paths in the configuration and start a new session in `PROJECT`. |
| A downloaded model still shows `download` | Save the shared data folder from step 2, download the model again and start a new session. |
| `No module named 'clipflow'` | The script ran with another Python. Use `PYTHON`. |
| `clipflow` opens something else or fails | The installed desktop app may be first on `PATH`. Run `uv run --no-sync clipflow` from `CLIPFLOW`. |
| ClipFlow works in the wrong folder | Correct the `--workspace` path. In Codex run step 4 again. |
| A note from Live is missing | The user saves a note with **Enter**, then asks you to read it. |
| Live should open by itself, or never | **Settings → General → Live on new edits** |

The desktop app from [Releases](https://github.com/Moriae1337/ClipFlow/releases) has Live and the MCP server but no Python for editing
scripts. Use the steps above for a complete setup.
