# ClipFlow worker

Release builds place `ClipFlow.exe` in this directory. It is a standalone
Windows executable generated through `scripts/worker_entry.py`; extension users do not
need Python, uv, or a terminal.

FFmpeg and FFprobe are bundled with the executable. Model weights for dialogue
are downloaded separately on first use.

Run `powershell -ExecutionPolicy Bypass -File scripts/build-worker.ps1` from
the repository root to produce it.
