<#
.SYNOPSIS
Join an Oscar-AI bot to a self-hosted private lobby on Windows using its invite code.

.EXAMPLE
.\server\join_ai.ps1 ABC12345
.\server\join_ai.ps1 ABC12345 OscarAI-2 --host 192.168.1.10
#>
param(
    [Parameter(Position = 0)]
    [string]$Code,
    [Parameter(Position = 1)]
    [string]$Name = "OscarAI",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

if (-not $Code) {
    Write-Error "Usage: .\server\join_ai.ps1 <INVITE_CODE> [AI_NAME] [extra join_lobby.ts flags, e.g. --host 192.168.1.10]"
    exit 1
}

. (Join-Path $PSScriptRoot "windows_env.ps1")

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OfDir = Join-Path $Root "vendor\OpenFrontIO"
$RustBin = Join-Path $Root "target\release\front-live-client.exe"

Ensure-OfficialNode $Root

if (-not (Test-Path $RustBin)) {
    Write-Host "Building front-live-client release binary..."
    Push-Location $Root
    try {
        & cargo build --release -p front-live-client
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally {
        Pop-Location
    }
}

$Ruleset = if ($env:RULESET) { $env:RULESET } else { "frontwars" }
$OfWeights = Join-Path $Root "weights\strategy_net_openfront.fwai"
$FwWeights = Join-Path $Root "weights\strategy_net.fwai"
$StrategyWeights = if ($Ruleset -eq "openfront" -and (Test-Path $OfWeights)) { $OfWeights } else { $FwWeights }

$NodeExe = (Get-Command node).Source
$TsxCli = Get-TsxCliPath $OfDir

$JoinArgs = @(
    $TsxCli,
    (Join-Path $Root "server\join_lobby.ts"),
    "--code", $Code,
    "--name", $Name,
    "--ruleset", $Ruleset,
    "--start-weights", (Join-Path $Root "weights\start_net.fwai"),
    "--strategy-weights", $StrategyWeights,
    "--rust-bin", $RustBin
)
if ($ExtraArgs) {
    $JoinArgs += $ExtraArgs
}

Push-Location $OfDir
try {
    & $NodeExe @JoinArgs
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
