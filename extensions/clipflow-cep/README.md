# ClipFlow CEP extension

This is the distributable After Effects panel. The user-facing package is a
signed `.zxp`; it includes this panel and `worker/ClipFlow.exe`.

## Build a release

The Windows build includes Python dependencies, FFmpeg, and FFprobe. Run the
build from the project's prepared environment with the `vlm`, `semantic` and `dialogue`
dependencies installed. It intentionally does not synchronize that environment.
Provision the pinned MiniLM snapshot before building; see
[local search setup](../../docs/catalog-edit.md#local-search-setup). The build
includes its weights and runtime for offline catalog search. Dialogue services
remain available for existing plans; new catalog edits do not select dubbing.

1. Build the worker from the repository root:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/build-worker.ps1
   ```

2. Package and sign it with Adobe `ZXPSignCmd` and your certificate:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/package-zxp.ps1 -Certificate .\certs\clipflow.p12 -CertificatePassword '<password>'
   ```

The signed package is written to `dist/ClipFlow-<manifest-version>.zxp`. Do not distribute
the unsigned development package.

## Install and use

1. Close After Effects and install the signed ZXP with a CEP-compatible ZXP
   installer.
2. Restart After Effects and open **Window > Extensions > ClipFlow**.
3. Enable **Preferences > Scripting & Expressions > Allow Scripts to Write
   Files and Access Network** if After Effects requests file/network access.
4. Choose one source video, music, duration and a creative brief. Enter your
   OpenAI API key. Generation uses the catalog with at most 16 fresh requests,
   including missing descriptions and repairs. The catalog is stored next to
   the source in `.clipflow-library`, outside the extension installation.

Generation runs asynchronously through CEP Node.js with a hidden worker window.
Progress and bounded log excerpts are read in the panel, without polling through
After Effects' ExtendScript thread. Composition import still uses ExtendScript
after generation completes.

The panel can also import an existing `.edit_plan.json`, including editable
dialogue layers. New catalog edits currently omit dubbing. The packaged worker is
Windows-only. Installation and rendering inside After Effects must be checked
on the target machine.

## Import from the ClipFlow MCP server

Open this updated panel and wait for **MCP import ready.** The MCP agent can call
`import_edit_to_ae(job_id)` for a completed job and poll the same call until AE
confirms the composition. The panel imports automatically using the same importer
as the manual button; footage, music and dialogue remain editable layers.

The bridge uses authenticated loopback HTTP and a session discovery file in the
user's temporary directory. Keep AE and MCP under the same user and temporary
directory. Only one ClipFlow panel should be open. Reopen the panel after updating
its files, and restart the MCP connection to load the new command. See
[`docs/mcp.md`](../../docs/mcp.md) for receipt/retry and recovery behavior.
