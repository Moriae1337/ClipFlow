# Set up ClipFlow for the user

You are a coding agent. The user wants to edit video with ClipFlow in the folder where they started you.
Use plain words, since they may never have used a terminal. Ask before you install anything or change their
configuration. Never ask for API keys in chat.

## 1. Check the programs

ClipFlow needs `git`, `uv`, `ffmpeg` and `ffprobe`, and about 1 GB of disk space. Install only what is missing.

| System | Commands |
| --- | --- |
| Windows | `winget install Git.Git`, `winget install astral-sh.uv`, `winget install Gyan.FFmpeg` |
| macOS | `brew install git uv ffmpeg-full`, then put `$(brew --prefix ffmpeg-full)/bin` first in `PATH` in `~/.zshrc` |
| Ubuntu, Debian | `sudo apt install git ffmpeg curl`, then `curl -LsSf https://astral.sh/uv/install.sh \| sh` |

If a new program is not found, ask the user to restart you in the same folder and continue from here.

## 2. Install ClipFlow

Clone it into the user's home folder, outside their footage, and keep it there. If it is already installed, skip to step 3.

```sh
git clone https://github.com/Moriae1337/ClipFlow.git
cd ClipFlow
uv sync --locked
```

## 3. Connect the video folder

Run this in the ClipFlow folder with the full path of the user's video folder. Repeat it for every new video folder.

```sh
uv run --no-sync clipflow setup "VIDEO_FOLDER" --agent claude
```

For `--agent` use `claude`, `codex`, `gemini` or `antigravity`. The command adds the editing guides, connects you to ClipFlow
and renders a test video. Models go to `ClipFlowData` in the home folder. Add `--data "FOLDER"` to keep them elsewhere.

**Check:** the last line starts with `Done`. Otherwise fix the line marked `FAILED` and run it again.

## 4. Hand over

Ask the user to start a **new session** in the video folder, and to approve ClipFlow if asked. Suggest a first request with
their own file names:

> Use ClipFlow to turn clip1.mp4 and clip2.mp4 into a 10 second teaser with music.mp3. Show it in Live.

## Later

Run these in the ClipFlow folder, and tell the user the size before a download.

- **Models:** `uv run --no-sync clipflow download-model NAME`, where `NAME` is `sam` (masks, 214 MB), `rife` (slow motion, 11 MB),
  `bandit` (split voice and music, 139 MB) or `clap` (find sounds by description, 621 MB).
- **Captions:** `uv sync --locked --extra whisper`, then `download-model whisper` (about 1.6 GB).
- **Animated titles:** HyperFrames with Node.js 22.19 or newer. Save both paths as `CLIPFLOW_NODE_EXE` and `CLIPFLOW_HYPERFRAMES_CLI`
  in Live under **Settings**.
- **3D:** [Blender](https://www.blender.org/download/). Save an unusual location as `CLIPFLOW_BLENDER_EXE`.
- **API keys:** the user adds them in Live under **Settings → Services**.
- **Update:** close Live and all agent sessions, then run `git pull` and `uv sync --locked`. Add `--extra whisper` or captions stop working.
- **Something is wrong:** run `uv run --no-sync clipflow doctor --workspace "VIDEO_FOLDER" --full`. If the tools are missing or work
  in the wrong folder, repeat step 3 and start a new session.
