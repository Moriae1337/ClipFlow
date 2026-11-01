$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$destination = Join-Path $root "extensions\clipflow-cep\worker"
$staging = Join-Path $root "build\pyinstaller"
$built = Join-Path $staging "dist"

New-Item -ItemType Directory -Force -Path $destination, $staging, $built | Out-Null
$ffmpeg = (Get-Command ffmpeg -ErrorAction Stop).Source
$ffprobe = (Get-Command ffprobe -ErrorAction Stop).Source
Push-Location $root
try {
$semanticModel = & uv run --no-sync --extra semantic python -c "from huggingface_hub import snapshot_download; from clipflow.catalog.settings import MODEL, REVISION; print(snapshot_download(MODEL, revision=REVISION, local_files_only=True))"
if ($LASTEXITCODE -ne 0) { throw "Prepare the local semantic model first; see docs/catalog-edit.md#local-search-setup." }
& uv --cache-dir .clipflow-cache/uv run --no-sync --with pyinstaller python -m PyInstaller --noconfirm --clean --onefile --name ClipFlow `
    --paths $root --distpath $built --workpath $staging --specpath $staging `
    --add-binary "$ffmpeg;." --add-binary "$ffprobe;." `
    --collect-submodules clipflow `
    --collect-all librosa --collect-all cv2 --collect-all PIL --collect-all faster_whisper `
    --collect-all ctranslate2 --collect-all demucs --collect-all torch --collect-all google.genai `
    --collect-all sentence_transformers --collect-all transformers --collect-all tokenizers --collect-all safetensors `
    --add-data "$semanticModel;semantic-model" `
    --hidden-import scenedetect --hidden-import soundfile `
    (Join-Path $root "scripts\worker_entry.py")
if ($LASTEXITCODE -ne 0) { throw "Worker build failed." }
Copy-Item -LiteralPath (Join-Path $built "ClipFlow.exe") -Destination $destination -Force
} finally {
    Pop-Location
}
