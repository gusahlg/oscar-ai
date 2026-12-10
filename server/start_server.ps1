<#
.SYNOPSIS
Start the self-hosted FrontWars/OpenFront development server + browser UI on Windows.

.EXAMPLE
.\server\start_server.ps1
#>
$ErrorActionPreference = "Stop"

. (Join-Path $PSScriptRoot "windows_env.ps1")

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OfDir = Join-Path $Root "vendor\OpenFrontIO"

Ensure-OfficialNode $Root

if (-not (Test-Path (Join-Path $OfDir "node_modules"))) {
    Write-Host "Bootstrapping vendor\OpenFrontIO (one-time setup)..."
    $VendorDir = Join-Path $Root "vendor"
    New-Item -ItemType Directory -Path $VendorDir -Force | Out-Null
    if (-not (Test-Path (Join-Path $OfDir ".git"))) {
        & git clone --depth 1 https://github.com/openfrontio/OpenFrontIO.git $OfDir
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Push-Location $OfDir
    try {
        $NpmExe = Get-NpmExe
        & $NpmExe ci --ignore-scripts --engine-strict=false
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally {
        Pop-Location
    }
}

Write-Host "Starting self-hosted FrontWars/OpenFront multiplayer server + browser UI..."
Write-Host "  Browser UI:   http://localhost:9000"
Write-Host "  Master API:   http://localhost:3000"
Write-Host "  Workers:      ws://localhost:3001 (w0), ws://localhost:3002 (w1)"
Write-Host ""
Write-Host "Create a Private Lobby in the browser, set Win Threshold to 72% for FrontWars rules,"
Write-Host "copy the invite code, and run:  .\server\join_ai.ps1 <INVITE_CODE>"

Push-Location $OfDir
try {
    $NpmExe = Get-NpmExe
    & $NpmExe run dev
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
