<p align="center">
  <img src="clipflow/live/window/clipflow.svg" width="80" alt="">
</p>
<h1 align="center">ClipFlow</h1>
<p align="center"><strong>Edit local video with an AI agent. Give feedback right on the frame.</strong></p>

ClipFlow connects an AI agent to local footage, audio and an editable timeline through MCP. Use ClipFlow Live to review cuts frame by frame, compare versions and mark changes directly on the picture.

## Install and run

Use Python 3.10 or later and [uv](https://docs.astral.sh/uv/). Put FFmpeg and FFprobe on your PATH. The base installation includes Live and the MCP server.

```sh
git clone https://github.com/Moriae1337/ClipFlow.git
cd ClipFlow
uv sync --locked
uv run --no-sync clipflow live
```

Drop a video into the window or press **Ctrl+O**. ClipFlow keeps a playback copy and leaves the original untouched. Press **Space** to play, **←** or **→** to step, and **M** to draw and write a note. Press **Enter** to save it. **F1** opens the full shortcut list.

## Connect an agent

ClipFlow provides editing tools over the Model Context Protocol (MCP). Use a compatible client such as Codex or Claude Code. Choose an existing workspace containing your media. It can be separate from this checkout.

From the checkout, test the server with your own workspace path.

```sh
uv run --no-sync clipflow-mcp --workspace /absolute/path/to/your/edit
```

The server waits for a client on standard input. Stop the test with **Ctrl+C**. Configure your client to launch the server itself. For a client that accepts JSON, replace both paths below. On Windows the executable is `.venv/Scripts/clipflow-mcp.exe`.

```json
{
  "mcpServers": {
    "clipflow": {
      "command": "/absolute/path/to/ClipFlow/.venv/bin/clipflow-mcp",
      "args": ["--workspace", "/absolute/path/to/your/edit"]
    }
  }
}
```

Open that workspace in your client and ask for a first cut. To review the same project manually, run `uv run --no-sync clipflow live --project /absolute/path/to/your/edit` from the checkout.

**Notes stay local until your agent checks them.** Ask it to read Live comments and publish a revision. Press **N** to see replies, **C** to compare cuts, **W** to wipe between them and **Shift+C** to add more versions.

## Working with local media

- Preview a short passage before exporting. When render reuse is enabled, ClipFlow can keep unchanged sections. Transitions can link adjacent shots.
- Keep shared sounds, graphics and model weights across projects. Check what your agent sends to its provider and only run scripts you trust.
- Ask the agent for `project_context(guide_for="docs")` to list the built-in rendering topics.

## Development

Read the [package map](clipflow/README.md). Import directly from the defining module. Former names in `clipflow.moved` support saved effects and installed launchers.

```sh
uv run --no-sync ruff check .
uv run --no-sync python -m pytest -q --capture=sys -m core
```

[Packaging](packaging/README.md) · [MIT license](LICENSE)
