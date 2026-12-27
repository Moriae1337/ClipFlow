# ClipFlow packaging

This folder holds the cross-platform packaging foundation for turning ClipFlow
into standalone desktop installers without requiring end users to install Python.

## What gets built

Each platform produces one shared directory containing three executables backed
by the same `_internal/` Python runtime (so PySide6, OpenCV, NumPy, SciPy, PyAV
and librosa are stored only once):

| Executable | Console | Purpose |
| --- | --- | --- |
| `ClipFlowLive.exe` on Windows, `ClipFlow` elsewhere | No | Double-click launcher for the ClipFlow Live desktop player |
| `clipflow` | Yes | CLI entry point (`clipflow live --check`, `clipflow blender`, ...) |
| `clipflow-mcp` | Yes | Stdio MCP server for AI agents (Codex, Claude, etc.) |

The bundle excludes heavy PyTorch packages (`torch`, `transformers`,
`sentence_transformers`, `demucs`, `sam2`, `tensorflow`) by default so the
installer stays small. Optional AI model weights continue to download on demand
into the user's ClipFlow data/cache folders. When `onnxruntime` is installed in
the build environment, `clipflow.spec` bundles it automatically unless
`CLIPFLOW_BUNDLE_ONNX=0` is set.

## Layout

- `clipflow.spec`: Unified PyInstaller 6 `--onedir` spec (also creates
  `ClipFlow.app` on macOS).
- `shared_archive.py`: Directs the three Windows launchers to one
  `_internal/clipflow.pyz` before PyInstaller installs its importer. Keep the
  launchers and archive together. Run `build.py verify` after upgrading
  PyInstaller because this step uses its bootloader internals.
- `launch_live.py`: Windowed entry point. Windows needs a name distinct from
  `clipflow.exe` even on case-insensitive filesystems.
- `rthook_clipflow.py`: Runtime hook that prepends bundled `bin/` (FFmpeg and
  FFprobe) to `PATH` and sets `CLIPFLOW_FROZEN=1`.
- `build.py`: Cross-platform helper to stage FFmpeg, generate `clipflow.icns`
  on macOS, run PyInstaller and smoke-test the built executables.
- `windows/clipflow.iss`: Inno Setup 6 installer script (per-user by default,
  optional desktop shortcut and user `PATH` registration for AI agents).
- `macos/build_dmg.sh`: Signs `ClipFlow.app` (ad-hoc by default, Developer ID +
  notarization when env vars are set) and packs a drag-to-Applications `.dmg`.
- `linux/build_linux.sh`: Builds a portable `.tar.gz` and a Debian/Ubuntu `.deb`
  package with `clipflow.desktop` and the scalable SVG icon.

## Building locally

Build the PyInstaller bundle inside the project environment (install
PyInstaller first, for example via `uvx` or a build environment without touching
`uv.lock`):

```bash
uv run --no-sync --with pyinstaller python packaging/build.py app --ffmpeg-dir /path/to/ffmpeg/bin
uv run --no-sync python packaging/build.py verify
```

Then build the platform installer:

- **Windows** (requires Inno Setup 6):
  ```powershell
  iscc /DAppVersion=0.0.1 /DSourceDir=..\..\dist\ClipFlow packaging\windows\clipflow.iss
  ```
- **macOS** (Apple Silicon, built-in `codesign` and `hdiutil`):
  ```bash
  bash packaging/macos/build_dmg.sh
  ```
- **Linux** (`tar`, optional `dpkg-deb` for `.deb`):
  ```bash
  bash packaging/linux/build_linux.sh
  ```

## Windows online setup

Run `uv run --no-sync python packaging/build.py size` after packaging to see
the unpacked Windows size, each installer size, and the largest components
and files in decimal MB. Windows release builds include this report in the job
summary. The `_internal` entry counts only files directly inside that directory.
Model downloads and user data outside the bundle are excluded.

On supported Windows volumes, Setup uses `compact.exe` with XPRESS8K for
newly installed DLL, PYD and EXE files of at least 256 KiB under `_internal`.
Allow space for the full unpacked size during installation. Setup can finish
without compression, and copying the folder can expand the files again.
Run `python packaging/build.py size --bundle "C:\path\to\ClipFlow"` on the
installed folder to compare logical size with stored file data. The latter
excludes filesystem metadata and includes any extra files in that folder.

The release workflow builds `ClipFlowSetup.exe` after the Inno Setup installer.
The Rust console downloader uses the Windows system curl with HTTPS, shows
progress, and checks the exact byte count and SHA-256 before launching Setup.
It downloads the entire offline installer. Use the offline file directly for
private releases, machines without system curl, or disconnected installs.

To reproduce the build on Windows x64 with stable Rust and MSVC, first build
the offline installer above. Run this from the repository root with the
intended release tag, repository and app version.

```powershell
./packaging/windows/build-bootstrap.ps1 -Tag v0.0.1 -Repository Moriae1337/ClipFlow -Version 0.0.1
```

Publish both files from `dist/installers` on the same public GitHub release.
Sign the offline installer before building the downloader, then sign the
downloader. Replacing the installer requires rebuilding the downloader.
The embedded digest checks the payload only. Verify the downloader's origin
separately. A manual workflow run builds artifacts without publishing them.

## Known follow-ups before shipping v1 installers

- **FFmpeg licensing**: the CI smoke build uses GyanD's `essentials` build on
  Windows (GPL). Before distributing publicly, switch to an LGPL FFmpeg build
  or include the required GPL source offer/notices (or download FFmpeg on first
  launch).
- **Code signing**: Windows SmartScreen requires an Authenticode certificate;
  macOS Gatekeeper requires `APPLE_CODESIGN_IDENTITY` and
  `APPLE_NOTARY_KEYCHAIN_PROFILE` for Developer ID signing and notarization.
- **Versions**: bump `[project].version` in `pyproject.toml`; `build.py` and
  `clipflow.spec` read it as the single source of truth.
- **ONNX packaging**: once the ONNX migration updates `pyproject.toml` and
  `uv.lock`, confirm which runtime libraries and execution providers
  (CPU / DirectML / CoreML / CUDA) should ship in the base installer versus
  optional downloads.
