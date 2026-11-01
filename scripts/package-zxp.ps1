param(
    [string]$Certificate,
    [string]$CertificatePassword,
    [string]$ZXPSignCmd = "ZXPSignCmd"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$extension = Join-Path $root "extensions\clipflow-cep"
$worker = Join-Path $extension "worker\ClipFlow.exe"
$output = Join-Path $root "dist"
$stage = Join-Path ([System.IO.Path]::GetTempPath()) ("clipflow-zxp-" + [guid]::NewGuid())

if (-not (Test-Path $worker)) { throw "Build the worker first: scripts\build-worker.ps1" }
New-Item -ItemType Directory -Force -Path $output, $stage | Out-Null
[xml]$manifest = Get-Content -LiteralPath (Join-Path $extension "CSXS\manifest.xml") -Raw
$version = [string]$manifest.ExtensionManifest.ExtensionBundleVersion
if ($version -notmatch '^\d+\.\d+\.\d+$') { throw "Invalid extension version in manifest." }
$package = Join-Path $output ("ClipFlow-" + $version + ".zxp")
$pendingPackage = Join-Path $output ("ClipFlow-" + $version + "-" + [guid]::NewGuid() + ".zxp")

try {
    Copy-Item -Path (Join-Path $extension "*") -Destination $stage -Recurse
    if ($Certificate) {
        # ZXPSignCmd can report success without replacing an existing output.
        # Always sign a fresh path and publish only after verification.
        & $ZXPSignCmd -sign $stage $pendingPackage $Certificate $CertificatePassword
        if ($LASTEXITCODE -ne 0) { throw "ZXPSignCmd could not sign the ZXP." }
        if (-not (Test-Path -LiteralPath $pendingPackage)) { throw "The signed ZXP was not created." }
        & $ZXPSignCmd -verify $pendingPackage
        if ($LASTEXITCODE -ne 0) { throw "The ZXP signature verification failed." }
    } else {
        Compress-Archive -Path (Join-Path $stage "*") -DestinationPath ($pendingPackage + ".zip") -Force
        Move-Item -LiteralPath ($pendingPackage + ".zip") -Destination $pendingPackage -Force
        Write-Warning "Created an unsigned development ZXP. Sign releases with -Certificate."
    }
    Move-Item -LiteralPath $pendingPackage -Destination $package -Force
} finally {
    if (Test-Path -LiteralPath $pendingPackage) { Remove-Item -LiteralPath $pendingPackage -Force }
    if (Test-Path -LiteralPath ($pendingPackage + ".zip")) { Remove-Item -LiteralPath ($pendingPackage + ".zip") -Force }
    $resolvedStage = [System.IO.Path]::GetFullPath($stage)
    $temporaryRoot = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath()).TrimEnd('\') + '\'
    if (-not $resolvedStage.StartsWith($temporaryRoot, [System.StringComparison]::OrdinalIgnoreCase) -or
        -not ([System.IO.Path]::GetFileName($resolvedStage)).StartsWith("clipflow-zxp-")) {
        throw "Refusing to remove a staging directory outside the temporary root."
    }
    Remove-Item -LiteralPath $stage -Recurse -Force
}

Write-Host "Created $package"
