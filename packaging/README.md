# ClipFlow installers

For a **test build**, run the [Release workflow](../.github/workflows/release.yml)
manually **from a branch**. Download the artifacts from the workflow run.
A **`v*` tag** triggers publication to GitHub Releases after the builds pass.
Rerunning on a tag can replace existing files.

Each package includes Python, Live, `clipflow` and `clipflow-mcp`. Model weights
download separately. Build on the target OS. Packages go to `dist/installers/`.

## Build locally

Run from the repository root with uv and Python 3.12, as in CI.

```sh
uv sync --locked --extra dev
uv run --no-sync python packaging/build.py version
```

Choose one platform below. Each sequence builds the app, checks its launchers
and creates the offline package. Stop if a check fails.

### Windows x64

Put Inno Setup 6 (`iscc`) on PATH. Replace the example directory with the
folder containing both `ffmpeg.exe` and `ffprobe.exe`.

```powershell
uv run --no-sync --with pyinstaller python packaging/build.py app --clean --ffmpeg-dir "C:\ffmpeg\bin"
uv run --no-sync python packaging/build.py verify
$version = uv run --no-sync python packaging/build.py version
iscc "/DAppVersion=$version" "/DSourceDir=..\..\dist\ClipFlow" packaging\windows\clipflow.iss
```

Run the setup EXE as the current user. Restart terminals and agent sessions
after enabling PATH registration. Uninstall preserves projects and existing PATH entries.

The Windows wizard offers a preselected MCP task for Codex, Claude Code and Gemini CLI.
It registers the absolute path to the installed server and the same workspace as Live
(normally `%LOCALAPPDATA%\ClipFlow\Workspace`). Restart each client after installation.
Existing ClipFlow registrations are preserved. A silent update skips registration.
To opt in during a silent install, pass `/MCP=1 /TASKS="mcp,addtopath"`.
Uninstall removes only unchanged registrations created by this installation.

If the small downloader cannot reach a release URL, it retries through the GitHub
asset API and verifies the same pinned size and SHA-256 before launch. Both routes
can use the same CDN. For offline setup, download the full Windows setup EXE directly.

### macOS arm64

Use Homebrew `ffmpeg-full` for the zscale and rubberband filters.
The DMG script signs locally by default. Set `APPLE_CODESIGN_IDENTITY` and
`APPLE_NOTARY_KEYCHAIN_PROFILE` for Developer ID signing and notarization.

```bash
uv run --no-sync --with pyinstaller python packaging/build.py app --clean --ffmpeg-dir "$(brew --prefix ffmpeg-full)/bin"
uv run --no-sync python packaging/build.py verify
bash packaging/macos/build_dmg.sh
```

Open the DMG and drag ClipFlow to Applications. The CLI and MCP server
are in `/Applications/ClipFlow.app/Contents/MacOS/`.

### Linux x64

CI targets Ubuntu 24.04 with system FFmpeg. Install the Qt XCB dependencies
listed in [build_linux.sh](linux/build_linux.sh), plus `tar`, `xz` and
`dpkg-deb` for the Debian package.

```bash
uv run --no-sync --with pyinstaller python packaging/build.py app --clean
uv run --no-sync python packaging/build.py verify
bash packaging/linux/build_linux.sh
```

Install the downloaded package with `sudo apt install ./clipflow_0.0.1_amd64.deb`
or extract the portable archive and run `./ClipFlow/ClipFlow`.

## Verify the package

Run [verify_runtime.py](verify_runtime.py) from the checkout against the installed
or mounted app. It starts Live, checks H.264 encoding and probing, and initializes MCP.
Use the command for your platform and adjust the path as needed.

| Platform | Command |
| --- | --- |
| Windows | `uv run --no-sync python packaging/verify_runtime.py "C:\path\to\ClipFlow"` |
| macOS | `uv run --no-sync python packaging/verify_runtime.py /Applications/ClipFlow.app` |
| Linux | `xvfb-run -a uv run --no-sync python packaging/verify_runtime.py /opt/clipflow` |

Run `uv run --no-sync python packaging/build.py size` for package sizes.
Add `--bundle "C:\path\to\ClipFlow"` to measure a Windows installation.
The target is 300 decimal MB before model downloads. Allow space for the
uncompressed app even on NTFS volumes that support compression.

## Online setup

CI builds a downloader for each platform. It uses system curl to fetch the
full package from a public release and verifies its size and SHA-256 before
opening it. Use the offline package for private releases or offline installs.

| Downloader | What it does |
| --- | --- |
| `ClipFlowSetup.exe` | Starts the Windows installer |
| `ClipFlowSetup-macos-arm64` | Mounts the DMG |
| `ClipFlowSetup-linux-x86_64` | Extracts the archive into a new `./ClipFlow` directory |

On macOS and Linux, run `chmod +x` on the downloader before launching it.
To rebuild locally, install stable Rust and use the matching offline package.
Windows also needs MSVC. Replace the example tag, repository and version as needed.

```powershell
./packaging/windows/build-bootstrap.ps1 -Tag v0.0.1 -Repository Moriae1337/ClipFlow -Version 0.0.1
```

```bash
bash packaging/build-bootstrap.sh v0.0.1 Moriae1337/ClipFlow 0.0.1
```

## Desktop updates

Packaged Live checks the public GitHub Releases feed for
`Moriae1337/ClipFlow` at startup when a check is due, then daily.
It rechecks pending updates on restart. Source checkouts skip this feature.
Open **Settings → Updates** to check manually, disable automatic checks or
opt into background downloads. Packages stay in the user's Downloads folder.

Publish stable releases as `vMAJOR.MINOR.PATCH`. Match both `pyproject.toml`
and `clipflow.__version__`. Keep the full installer names produced by CI.
Live verifies the size and SHA-256 digest from the GitHub release asset.
This relies on the release account and does not verify a separate publisher signature.

On Windows, finish renders and close MCP servers first. Confirm installation
to close Live and run Setup in the current installation directory. Recent
agent activity in the current project postpones installation. On macOS and
Linux, open the downloaded package folder and complete the upgrade manually.
Linux uses the Debian package for `/opt/clipflow` and the archive elsewhere.

To test an upgrade, install a packaged build with a lower version than the
latest public stable release. Check the offered version and release notes,
download the package, restart Live and confirm it reuses the verified file.
After installation, check the displayed version, existing project and PATH.

## Before publishing

- Match the release tag to the version printed by `packaging/build.py version`.
- Update [release-notes.md](release-notes.md). Live links to it before an upgrade.
- Review redistribution terms for bundled FFmpeg builds and libraries.
- Check which ONNX providers ship in the app. [clipflow.spec](clipflow.spec)
  includes installed ONNX Runtime by default. Use `--no-onnx` to omit it or
  `--bundle-ml` to include heavy ML dependencies.
- Sign the offline package first, build the downloader, then sign the downloader.
  Rebuild it whenever the package changes. Publish both on the same release.
  Verify the downloader's origin separately.
- Test fresh installs and upgrades. On Windows, check PATH and the existing
  workspace after reinstalling. CI also checks uninstall on Windows and Linux.
