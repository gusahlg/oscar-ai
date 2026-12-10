<#
.SYNOPSIS
One-command Windows launcher for Oscar-AI private multiplayer (Server + Gateway + optional Cloudflare Tunnel).

.EXAMPLE
.\server\play.ps1
.\server\play.ps1 -Local
.\server\play.ps1 -OpenFront -Port 8080
#>
[CmdletBinding()]
param(
    [switch]$OpenFront,
    [switch]$FrontWars,
    [switch]$Local,
    [switch]$Tailscale,
    [int]$Port = 8080,
    [switch]$Help,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

$Ruleset = "frontwars"
$TunnelMode = "cloudflare"

if ($OpenFront) { $Ruleset = "openfront" }
if ($FrontWars) { $Ruleset = "frontwars" }
if ($Local) { $TunnelMode = "local" }
if ($Tailscale) { $TunnelMode = "tailscale" }

foreach ($arg in $ExtraArgs) {
    switch -Wildcard ($arg) {
        "--openfront" { $Ruleset = "openfront" }
        "--frontwars" { $Ruleset = "frontwars" }
        "--local"     { $TunnelMode = "local" }
        "--tailscale" { $TunnelMode = "tailscale" }
        "--port=*"    { $Port = [int]($arg.Substring(7)) }
        "-h"          { $Help = $true }
        "--help"      { $Help = $true }
    }
}

if ($Help) {
    Write-Host "Usage: .\server\play.ps1 [-FrontWars|-OpenFront] [-Local|-Tailscale] [-Port 8080]"
    Write-Host "       (Also accepts --frontwars, --openfront, --local, --tailscale, --port=8080)"
    Write-Host ""
    Write-Host "One-command multiplayer launcher for playing with friends against Oscar-AI:"
    Write-Host "  * Boots the private server with FrontWars.io rules (72% win, separate Port/Factory pools, 35M MIRV, 70-tile SAM)"
    Write-Host "  * Opens a free HTTPS link via Cloudflare Quick Tunnel when cloudflared is installed (or http://localhost:$Port locally)"
    Write-Host "  * Adds a floating 'Oscar-AI' button inside your browser lobby so adding 1+ AIs takes 1 click"
    exit 0
}

. (Join-Path $PSScriptRoot "windows_env.ps1")

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OfDir = Join-Path $Root "vendor\OpenFrontIO"

Ensure-OfficialNode $Root
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Rust 'cargo' was not found on PATH. Install Rust from https://rustup.rs/ and try again."
}

$LogDir = Join-Path $env:TEMP "oscar-ai"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

$PidFile = Join-Path $LogDir "oscar-play.pids"
$ServerOutLog = Join-Path $LogDir "oscar-server.out.log"
$ServerErrLog = Join-Path $LogDir "oscar-server.err.log"
$GatewayOutLog = Join-Path $LogDir "oscar-gateway.out.log"
$GatewayErrLog = Join-Path $LogDir "oscar-gateway.err.log"
$CfOutLog = Join-Path $LogDir "oscar-cloudflared.out.log"
$CfErrLog = Join-Path $LogDir "oscar-cloudflared.err.log"

# Clean up any orphaned processes from an earlier crashed/interrupted run
if (Test-Path $PidFile) {
    foreach ($line in (Get-Content $PidFile -ErrorAction SilentlyContinue)) {
        if ($line -match '^\d+$') {
            Stop-ProcessTree ([int]$line)
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 400
}

$TrackedPids = New-Object System.Collections.Generic.List[int]
function Record-Pid([int]$ProcessId) {
    $TrackedPids.Add($ProcessId)
    Add-Content -Path $PidFile -Value $ProcessId
}

try {
    # 1. Ensure pure-Rust live-client binary is built and up to date
    Write-Host "[1/4] Checking pure-Rust Oscar-AI client binary..."
    Push-Location $Root
    try {
        & cargo build --release -p front-live-client --quiet
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }

    # 2. Ensure vendor/OpenFrontIO exists, apply opt-in FrontWars ruleset patch, and build web bundle if needed
    if (-not (Test-Path (Join-Path $OfDir "node_modules"))) {
        Write-Host "[2/4] Bootstrapping vendor\OpenFrontIO (one-time setup)..."
        $VendorDir = Join-Path $Root "vendor"
        New-Item -ItemType Directory -Path $VendorDir -Force | Out-Null
        if (-not (Test-Path (Join-Path $OfDir ".git"))) {
            & git clone --depth 1 https://github.com/openfrontio/OpenFrontIO.git $OfDir
            if ($LASTEXITCODE -ne 0) { throw "git clone OpenFrontIO failed with exit code $LASTEXITCODE" }
        }
        Push-Location $OfDir
        try {
            $NpmExe = Get-NpmExe
            & $NpmExe ci --ignore-scripts --engine-strict=false
            if ($LASTEXITCODE -ne 0) { throw "npm ci failed with exit code $LASTEXITCODE" }
        } finally {
            Pop-Location
        }
    }

    $NodeExe = (Get-Command node).Source
    $TsxCli = Get-TsxCliPath $OfDir

    Push-Location $OfDir
    try {
        $PatchOut = (& $NodeExe $TsxCli (Join-Path $Root "server\apply_frontwars_rules.ts") 2>&1) | Out-String
        if ($LASTEXITCODE -ne 0) {
            Write-Host $PatchOut
            throw "apply_frontwars_rules.ts failed with exit code $LASTEXITCODE"
        }
        Write-Host ($PatchOut.Trim())

        $StaticIndex = Join-Path $OfDir "static\index.html"
        $CfgTs = Join-Path $OfDir "packages\engine-lib\src\configuration\Config.ts"
        $EngTs = Join-Path $OfDir "packages\engine\src\configuration\EngineConfig.ts"
        $NeedsBuild = (-not (Test-Path $StaticIndex)) -or ($PatchOut -match "Patched |Applied ")
        if (-not $NeedsBuild) {
            $idxTime = (Get-Item $StaticIndex).LastWriteTimeUtc
            if ((Test-Path $CfgTs) -and ((Get-Item $CfgTs).LastWriteTimeUtc -gt $idxTime)) { $NeedsBuild = $true }
            if ((Test-Path $EngTs) -and ((Get-Item $EngTs).LastWriteTimeUtc -gt $idxTime)) { $NeedsBuild = $true }
        }
        if ($NeedsBuild) {
            Write-Host "[2/4] Building single-origin browser client bundle (~15s)..."
            $NpmExe = Get-NpmExe
            & $NpmExe run build-prod
            if ($LASTEXITCODE -ne 0) { throw "npm run build-prod failed with exit code $LASTEXITCODE" }
        }
    } finally {
        Pop-Location
    }

    # 3. Start OpenFrontIO Master (:3000) + Workers (:3001, :3002)
    $FwFlag = if ($Ruleset -eq "frontwars") { "1" } else { "0" }
    Write-Host "[3/4] Starting multiplayer cluster (ruleset=$Ruleset)..."

    $env:FRONTWARS_RULES = $FwFlag
    $env:GAME_ENV = "dev"
    $env:TURNSTILE_SITE_KEY = "1x00000000000000000000AA"
    $env:API_KEY = "WARNING_DEV_API_KEY_DO_NOT_USE_IN_PRODUCTION"
    $env:ADMIN_BOT_API_KEY = "WARNING_DEV_ADMIN_BOT_KEY_DO_NOT_USE_IN_PRODUCTION"
    $env:DOMAIN = "localhost"
    $env:GIT_COMMIT = "DEV"

    Remove-Item $ServerOutLog, $ServerErrLog, $GatewayOutLog, $GatewayErrLog, $CfOutLog, $CfErrLog -Force -ErrorAction SilentlyContinue

    $ServerArgLine = "$(Quote-Arg $TsxCli) src/server/Server.ts"
    $ServerProc = Start-Process -FilePath $NodeExe -ArgumentList $ServerArgLine -WorkingDirectory $OfDir `
        -NoNewWindow -PassThru -RedirectStandardOutput $ServerOutLog -RedirectStandardError $ServerErrLog
    Record-Pid $ServerProc.Id

    $ServerOk = $false
    for ($i = 0; $i -lt 60; $i++) {
        if (Test-HttpOk "http://127.0.0.1:3000/api/health") {
            $ServerOk = $true
            break
        }
        if ($ServerProc.HasExited) { break }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ServerOk) {
        Write-Host "ERROR: Multiplayer server failed to start on :3000."
        if (Test-Path $ServerOutLog) { Write-Host "--- stdout ---"; Get-Content $ServerOutLog -Tail 30 }
        if (Test-Path $ServerErrLog) { Write-Host "--- stderr ---"; Get-Content $ServerErrLog -Tail 30 }
        exit 1
    }

    # 4. Start Single-Port Gateway + In-Browser Oscar-AI Controller
    $GatewayScript = Join-Path $Root "server\gateway.ts"
    $GwArgLine = @(
        (Quote-Arg $TsxCli),
        (Quote-Arg $GatewayScript),
        "--port", $Port,
        "--master-port", "3000",
        "--base-worker-port", "3001",
        "--num-workers", "2",
        "--ruleset", $Ruleset
    ) -join " "
    $GwProc = Start-Process -FilePath $NodeExe -ArgumentList $GwArgLine -WorkingDirectory $OfDir `
        -NoNewWindow -PassThru -RedirectStandardOutput $GatewayOutLog -RedirectStandardError $GatewayErrLog
    Record-Pid $GwProc.Id

    $GwOk = $false
    for ($i = 0; $i -lt 40; $i++) {
        if (Test-HttpOk "http://127.0.0.1:$Port/oscar-ai/status") {
            $GwOk = $true
            break
        }
        if ($GwProc.HasExited) { break }
        Start-Sleep -Milliseconds 250
    }
    if (-not $GwOk) {
        Write-Host "ERROR: Gateway failed to start on :$Port."
        if (Test-Path $GatewayOutLog) { Write-Host "--- stdout ---"; Get-Content $GatewayOutLog -Tail 30 }
        if (Test-Path $GatewayErrLog) { Write-Host "--- stderr ---"; Get-Content $GatewayErrLog -Tail 30 }
        exit 1
    }

    $PublicUrl = "http://localhost:$Port"
    if ($TunnelMode -eq "cloudflare") {
        $CfCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
        if ($CfCmd) {
            Write-Host "[4/4] Opening instant free HTTPS tunnel (zero domain / zero account)..."
            $CfProc = Start-Process -FilePath $CfCmd.Source `
                -ArgumentList "tunnel --no-autoupdate --url http://127.0.0.1:$Port" `
                -NoNewWindow -PassThru -RedirectStandardOutput $CfOutLog -RedirectStandardError $CfErrLog
            Record-Pid $CfProc.Id

            for ($i = 0; $i -lt 80; $i++) {
                $cfText = ""
                if (Test-Path $CfErrLog) { $cfText += (Get-Content $CfErrLog -Raw -ErrorAction SilentlyContinue) }
                if (Test-Path $CfOutLog) { $cfText += (Get-Content $CfOutLog -Raw -ErrorAction SilentlyContinue) }
                if ($cfText -match "Registered tunnel connection" -and $cfText -match '(https://[a-zA-Z0-9-]+\.trycloudflare\.com)') {
                    $PublicUrl = $Matches[1]
                    break
                }
                if ($CfProc.HasExited) { break }
                Start-Sleep -Milliseconds 500
            }
            if ($PublicUrl -like "https://*") {
                Write-Host "  Tunnel connected! Waiting briefly for DNS propagation..."
                Start-Sleep -Seconds 5
            }
        } else {
            Write-Host "[4/4] cloudflared not found (install with 'winget install Cloudflare.cloudflared' for public friend links) - using local URL."
        }
    } elseif ($TunnelMode -eq "tailscale") {
        $TsCmd = Get-Command tailscale -ErrorAction SilentlyContinue
        if ($TsCmd) {
            Write-Host "[4/4] Exposing port $Port via Tailscale Funnel..."
            & $TsCmd.Source funnel --bg $Port
            $tsJson = (& $TsCmd.Source status --json 2>$null) | Out-String
            if ($tsJson) {
                $tsObj = $tsJson | ConvertFrom-Json
                if ($tsObj.Self.DNSName) {
                    $PublicUrl = "https://$($tsObj.Self.DNSName.TrimEnd('.'))"
                }
            }
        } else {
            Write-Host "[4/4] tailscale not found - falling back to local URL."
        }
    }

    if ($PublicUrl -like "https://*") {
        try {
            $pubBody = (@{ url = $PublicUrl } | ConvertTo-Json -Compress)
            Invoke-RestMethod -Uri "http://127.0.0.1:$Port/oscar-ai/public-url" -Method Post -ContentType "application/json" -Body $pubBody -TimeoutSec 3 | Out-Null
        } catch {}
    }

    Write-Host ""
    Write-Host "========================================================================"
    Write-Host "  OSCAR-AI PRIVATE MULTIPLAYER SERVER IS LIVE!  (Ruleset: $Ruleset)"
    Write-Host "========================================================================"
    Write-Host ""
    Write-Host "  Public Link (send to friends - zero installs, works in any browser):"
    Write-Host "    $PublicUrl"
    Write-Host ""
    Write-Host "  Local Link:"
    Write-Host "    http://localhost:$Port"
    Write-Host ""
    Write-Host "  How to play (10 seconds):"
    Write-Host "    1. Open the link above -> click 'Create Lobby' & pick any map"
    Write-Host "    2. Click 'Oscar-AI' (bottom-right) -> click '+ Add Oscar-AI'"
    Write-Host "    3. Click 'Copy Friend Link' & paste it in Discord for your friends"
    Write-Host "    4. Press Start Game!"
    Write-Host ""
    Write-Host "  (Press Ctrl+C here when finished to cleanly stop server + tunnel)"
    Write-Host "========================================================================"
    Write-Host ""

    # Stream gateway stdout/stderr until Ctrl+C or gateway exits
    $outOffset = 0
    $errOffset = 0
    while (-not $GwProc.HasExited) {
        if (Test-Path $GatewayOutLog) {
            $lines = @(Get-Content $GatewayOutLog -ErrorAction SilentlyContinue)
            if ($lines.Count -gt $outOffset) {
                for ($i = $outOffset; $i -lt $lines.Count; $i++) {
                    Write-Host $lines[$i]
                }
                $outOffset = $lines.Count
            }
        }
        if (Test-Path $GatewayErrLog) {
            $elines = @(Get-Content $GatewayErrLog -ErrorAction SilentlyContinue)
            if ($elines.Count -gt $errOffset) {
                for ($i = $errOffset; $i -lt $elines.Count; $i++) {
                    Write-Host $elines[$i] -ForegroundColor Yellow
                }
                $errOffset = $elines.Count
            }
        }
        Start-Sleep -Milliseconds 300
    }
} finally {
    Write-Host ""
    Write-Host "Shutting down Oscar-AI server, gateway, and tunnel..."
    foreach ($p in $TrackedPids) {
        Stop-ProcessTree $p
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}
