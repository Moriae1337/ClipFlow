# ClipFlow

AI-assisted first-cut generator for video editors.

`generate` (CLI) and MCP `start_edit` are the supported editing entry points. They index a
source, fill missing scene descriptions, plan chapters, retrieve footage and time the cut to
the music. Existing catalogs and exact model responses are reused, so a job with the same
source, music, model and output resumes instead of starting over.

## Local search setup

Generation checks the local encoder before any paid preparation. Install the semantic extra
and download its pinned weights once (public model weights, not source footage):

```bash
uv sync --extra semantic --extra vlm
uv run --extra semantic python -c "from huggingface_hub import snapshot_download; from clipflow.catalog.settings import MODEL, REVISION; snapshot_download(MODEL, revision=REVISION)"
```

Editing then loads these weights offline. The Windows worker build includes this snapshot;
restart a running MCP server after updating.

## Offline verification

The supported Python floor is 3.9. Check import, schema and planning contracts per
interpreter (it installs nothing):

```powershell
.\.venv\Scripts\python.exe scripts/check_python_support.py --python C:\path\to\py39\python.exe
```

Run the offline suite (excludes real FFmpeg rendering):

```powershell
.\.venv\Scripts\python.exe -m pytest -q --capture=sys --ignore=tests/test_ffmpeg_renderer.py --basetemp=.pytest_cache/offline-suite
```

New code imports canonical feature modules (`clipflow.planning`, `scenes`, `music`,
`dialogue`, `rendering`) and shared `clipflow.contracts`; application and bootstrap own
cross-feature composition. `VideoAnalysisCache` remains the one facade exception.
Refactors keep schema JSON, prompt literals, cache keys, time axes and failure order.
