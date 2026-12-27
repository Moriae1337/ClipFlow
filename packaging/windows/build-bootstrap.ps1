param(
    [Parameter(Mandatory)][ValidatePattern('^v[0-9A-Za-z._-]+$')][string]$Tag,
    [Parameter(Mandatory)][ValidatePattern('^[0-9A-Za-z._-]+/[0-9A-Za-z._-]+$')][string]$Repository,
    [Parameter(Mandatory)][ValidatePattern('^[0-9A-Za-z._-]+$')][string]$Version
)

$ErrorActionPreference = 'Stop'
$output = Join-Path $PSScriptRoot '../../dist/installers'
$installer = Get-Item -LiteralPath (Join-Path $output "ClipFlow-$Version-windows-x64-setup.exe")
if (!$installer.Length) { throw 'Empty Windows installer.' }
Push-Location "$PSScriptRoot/../bootstrap"
try {
    $env:CLIPFLOW_SETUP_URL = "https://github.com/$Repository/releases/download/$Tag/$($installer.Name)"
    $env:CLIPFLOW_SETUP_SHA256 = (Get-FileHash -LiteralPath $installer.FullName -Algorithm SHA256).Hash
    $env:CLIPFLOW_SETUP_BYTES = $installer.Length.ToString()
    cargo test --locked
    if ($LASTEXITCODE) { throw 'Downloader tests failed.' }
    cargo build --release --locked --target-dir target
    if ($LASTEXITCODE) { throw 'Downloader build failed.' }
    Copy-Item -LiteralPath target/release/clipflow-setup.exe -Destination "$output/ClipFlowSetup.exe"
    Get-Item "$output/ClipFlowSetup.exe", $installer.FullName | Select-Object Name, Length
} finally {
    Pop-Location
    Remove-Item Env:CLIPFLOW_SETUP_URL, Env:CLIPFLOW_SETUP_SHA256, Env:CLIPFLOW_SETUP_BYTES -ErrorAction SilentlyContinue
}
