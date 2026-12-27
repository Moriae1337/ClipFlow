# ClipFlow packaging

This folder holds the cross-platform packaging foundation for turning ClipFlow
into standalone desktop installers without requiring end users to install Python.

## What gets built

Build on the target OS. Three executables share the Python runtime and one
module archive. They live together in `dist/ClipFlow` on Windows and Linux,
or in `dist/ClipFlow.app/Contents/MacOS` on macOS.

| Executable | Console | Purpose |
| --- | --- | --- |
| `ClipFlowLive.exe` on Windows, `ClipFlowLive` on macOS, `ClipFlow` on Linux | No | ClipFlow Live desktop player |
| `clipflow` | Yes | CLI entry point (`clipflow live --check`, `clipflow blender`, ...) |
| `clipflow-mcp` | Yes | Stdio MCP server for AI agents (Codex, Claude, etc.) |

The bundle excludes heavy PyTorch packages (`torch`, `transformers`,
`sentence_transformers`, `demucs`, `sam2`, `tensorflow`) by default so the
installer stays small. Optional AI model weights continue to download on demand
into the user's ClipFlow data/cache folders. When `onnxruntime` is installed in
the build environment, `clipflow.spec` bundles it automatically unless
`CLIPFLOW_BUNDLE_ONNX=0` is set.

See the [Windows size audit](size-audit.md) for measured installer sizes,
codec removal tests and the checks needed before replacing a video reader.

## Layout

- `clipflow.spec`: Unified PyInstaller 6 `--onedir` spec (also creates
  `ClipFlow.app` on macOS).
- `shared_archive.py`: Directs the three launchers to one
  `clipflow.pyz` before PyInstaller installs its importer. Keep the
  launchers and archive together. Run `build.py verify` after upgrading
  PyInstaller because this step uses its bootloader internals.
- `launch_live.py`: Windowed entry point. Windows and macOS use a distinct
  name to avoid collisions with the CLI on case-insensitive filesystems.
- `rthook_clipflow.py`: Runtime hook that prepends bundled `bin/` (FFmpeg and
  FFprobe) to `PATH` and sets `CLIPFLOW_FROZEN=1`.
- `build.py`: Cross-platform helper to stage FFmpeg, generate `clipflow.icns`
  on macOS, run PyInstaller and smoke-test the built executables.
- `windows/clipflow.iss`: Inno Setup 6 installer script (current user only,
  optional desktop shortcut and user `PATH` registration for AI agents).
- `macos/build_dmg.sh`: Signs `ClipFlow.app` (ad-hoc by default, Developer ID +
  notarization when env vars are set) and packs a drag-to-Applications `.dmg`.
- `linux/build_linux.sh`: Builds a portable `.tar.xz` and a Debian/Ubuntu `.deb`
  package with `clipflow.desktop` and the scalable SVG icon.

## Building locally

Build the PyInstaller bundle inside the project environment (install
PyInstaller first, for example via `uvx` or a build environment without touching
`uv.lock`):

```bash
uv run --no-sync --with pyinstaller python packaging/build.py app --ffmpeg-dir /path/to/ffmpeg/bin
uv run --no-sync python packaging/build.py verify
```

Windows and macOS release jobs bundle FFmpeg and FFprobe. On macOS use
`--ffmpeg-dir "$(brew --prefix ffmpeg)/bin"` when building with Homebrew.
Linux uses the distribution's FFmpeg. Omit `--ffmpeg-dir` for that build.
Use a clean build when changing compression settings or switching environments.

Then build the platform installer:

- **Windows** (requires Inno Setup 6):
  ```powershell
  iscc /DAppVersion=0.0.1 /DSourceDir=..\..\dist\ClipFlow packaging\windows\clipflow.iss
  ```
- **macOS** (Apple Silicon, built-in `codesign` and `hdiutil`):
  ```bash
  bash packaging/macos/build_dmg.sh
  ```
- **Linux** (`tar`, `xz`, optional `dpkg-deb` for `.deb`):
  ```bash
  bash packaging/linux/build_linux.sh
  ```

## macOS and Linux installation

The release workflow builds each package on its target OS. These packages
contain Python, Live, the CLI and MCP. Model weights are separate downloads.

### macOS on Apple Silicon

Open the DMG and drag ClipFlow into Applications. Open ClipFlow from Finder.
The default workspace is `~/Library/Application Support/ClipFlow/Workspace`.
To configure an agent, use `/Applications/ClipFlow.app/Contents/MacOS/clipflow-mcp`
with `--workspace` and the absolute path to your project. The `clipflow` CLI
is in the same directory. Local ad-hoc builds lack Developer ID notarization.

### Linux x86-64

The release job targets Ubuntu 24.04. Install the package with
`sudo apt install ./clipflow_0.0.1_amd64.deb` using the downloaded version.
This installs FFmpeg and the desktop dependencies. Launch ClipFlow from the
application menu. The CLI and MCP server are in `/usr/bin`.

For a portable install on a compatible desktop, install the dependencies
listed in `linux/build_linux.sh` first, including FFmpeg and the Qt XCB
libraries. Extract the tarball and run `./ClipFlow/ClipFlow`. The CLI and
MCP server sit beside it. The default workspace is
`$XDG_DATA_HOME/clipflow/workspace` or `~/.local/share/clipflow/workspace`.

On both platforms, use `clipflow live --project /path/to/project` to open
an existing workspace. Launches from the agent keep the requested folder.
The release job checks the mounted DMG, extracted archive and installed
Debian package with a temporary home. It starts Live, encodes and probes
one H.264 frame and initializes MCP. To repeat the checks locally, run
`uv run --no-sync python packaging/verify_runtime.py /path/to/ClipFlow.app`
on macOS or `xvfb-run -a uv run --no-sync python packaging/verify_runtime.py /opt/clipflow`
on Linux from the development checkout.

## Windows installation

Setup installs under the current user's Programs directory. Start menu,
desktop and finish-page launches use `%LOCALAPPDATA%\ClipFlow\Workspace`.
If an older installation already has `output\live` in the application folder,
its shortcuts keep using that workspace. Command-line launches keep their
working directory. Uninstall leaves user projects in place.

The optional PATH task takes effect in newly opened terminals and agent
sessions. Setup records the entry only when it adds one. Uninstall leaves
pre-existing entries alone. If PATH registration fails, use the full paths
to `clipflow.exe` and `clipflow-mcp.exe` in the installation directory.

The Windows release job installs twice on a disposable runner, checks the
user PATH, starts Live offscreen, initializes MCP and uninstalls. To rerun
only the clean-profile launch checks on an existing installation, run
`uv run --no-sync python packaging/verify_runtime.py "C:\path\to\ClipFlow"`
from the development checkout.

## Package sizes

Run `uv run --no-sync python packaging/build.py size` after packaging to see
the unpacked size, each installer size, and the largest components
and files in decimal MB. Release builds include this report in the job
summary. The `_internal` entry counts only files directly inside that directory.
Model downloads and user data outside the bundle are excluded.

On Windows, Inno Setup compresses the Python modules together. On supported
NTFS volumes, Setup uses `compact.exe` with LZX on newly installed application
files of at least 16 KiB. It queues only files written by Setup. The other
platforms keep Python's per-module compression.
Allow space for the full unpacked size during installation. Setup can finish
without compression, and copying the folder can expand the files again.
Run `python packaging/build.py size --bundle "C:\path\to\ClipFlow"` on the
installed folder to compare logical size with stored file data. The latter
excludes filesystem metadata and includes any extra files in that folder.
The Windows release job also runs this check on a fresh installation, including
the uninstaller. The target is 300 decimal MB before downloading models.

The standard Windows build uses the Hub's HTTPS download path without the
Xet accelerator. It omits scikit-learn (unused librosa clustering), Pygments
(colored developer diagnostics) and the legacy Requests TLS fallback when
Python supports SNI. The optional ML build keeps its full dependency graph.

## Online setup

The release workflow builds a native downloader from `bootstrap/` after each
package. It uses system curl over HTTPS, shows progress, and checks the exact
byte count and SHA-256 before opening the package. It downloads the entire
package. Use the offline file directly for
private releases, machines without system curl, or disconnected installs.

| Target | Downloader | Action after verification |
| --- | --- | --- |
| Windows x64 | `ClipFlowSetup.exe` | Run Inno Setup |
| macOS arm64 | `ClipFlowSetup-macos-arm64` | Mount the read-only DMG. Drag ClipFlow to Applications. |
| Linux x64 | `ClipFlowSetup-linux-x86_64` | Extract with GNU tar and xz to a new `./ClipFlow` directory. Run `./ClipFlow/ClipFlow`. |

For a downloaded macOS or Linux binary, give the file execute permission
with `chmod +x` and run it from Terminal. Linux users can also install the
separate Debian package. To build the downloader on either OS, first build
the matching package, then run the following with stable Rust installed.

```bash
bash packaging/build-bootstrap.sh v0.0.1 Moriae1337/ClipFlow 0.0.1
```

To reproduce the build on Windows x64 with stable Rust and MSVC, first build
the offline installer above. Run this from the repository root with the
intended release tag, repository and app version.

```powershell
./packaging/windows/build-bootstrap.ps1 -Tag v0.0.1 -Repository Moriae1337/ClipFlow -Version 0.0.1
```

Publish matching files from `dist/installers` on the same public GitHub release.
Sign the offline installer before building the downloader, then sign the
downloader. Replacing the installer requires rebuilding the downloader.
The embedded digest checks the payload only. Verify the downloader's origin
separately. A manual workflow run builds artifacts without publishing them.

## Known follow-ups before shipping v1 installers

- **FFmpeg licensing**: review the redistribution terms for GyanD's Windows
  build, the macOS Homebrew build and their bundled libraries before publication.
- **Code signing**: Windows SmartScreen requires an Authenticode certificate;
  macOS Gatekeeper requires `APPLE_CODESIGN_IDENTITY` and
  `APPLE_NOTARY_KEYCHAIN_PROFILE` for Developer ID signing and notarization.
- **Versions**: bump `[project].version` in `pyproject.toml`; `build.py` and
  `clipflow.spec` read it as the single source of truth.
- **ONNX packaging**: once the ONNX migration updates `pyproject.toml` and
  `uv.lock`, confirm which runtime libraries and execution providers
  (CPU / DirectML / CoreML / CUDA) should ship in the base installer versus
  optional downloads.
