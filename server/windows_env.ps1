<#
.SYNOPSIS
Shared Windows runtime helpers for Oscar-AI PowerShell launcher scripts.
#>

function Test-OfficialNode([string]$NodeExePath) {
    if (-not (Test-Path $NodeExePath)) { return $false }
    try {
        $targetType = (& $NodeExePath -e "console.log(process.config && process.config.variables && process.config.variables.node_target_type || '')" 2>$null) | Out-String
        if ($LASTEXITCODE -ne 0) { return $false }
        # MSYS2 builds node as a shared library (libnode.dll), which cannot load standard Windows N-API
        # prebuilt addons like @rolldown/binding-win32-x64-msvc or @tailwindcss/oxide-win32-x64-msvc.
        if ($targetType.Trim() -eq "shared_library") { return $false }
        return $true
    } catch {
        return $false
    }
}

function Ensure-OfficialNode([string]$Root) {
    $cmd = Get-Command node -ErrorAction SilentlyContinue
    if ($cmd -and (Test-OfficialNode $cmd.Source)) {
        return
    }

    $vendorNodeDir = Join-Path $Root "vendor\node"
    $candidates = @(
        $vendorNodeDir,
        "$env:ProgramFiles\nodejs",
        "${env:ProgramFiles(x86)}\nodejs",
        "$env:LOCALAPPDATA\Programs\nodejs",
        "$env:USERPROFILE\scoop\shims",
        "$env:USERPROFILE\.volta\bin"
    )
    foreach ($dir in $candidates) {
        $exe = Join-Path $dir "node.exe"
        if (Test-OfficialNode $exe) {
            $env:PATH = "$dir;$env:PATH"
            return
        }
    }

    # Automatically bootstrap official portable Windows Node.js LTS into vendor\node (gitignored)
    $nodeVer = "v24.24.0"
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }
    $zipName = "node-$nodeVer-win-$arch.zip"
    $url = "https://nodejs.org/dist/$nodeVer/$zipName"
    $vendorDir = Join-Path $Root "vendor"
    $tmpZip = Join-Path $env:TEMP $zipName
    $extractRoot = Join-Path $env:TEMP "oscar-node-extract"

    Write-Host "Official Windows Node.js not found on PATH; downloading portable Node.js $nodeVer ($arch) into vendor\node..."
    New-Item -ItemType Directory -Path $vendorDir -Force | Out-Null
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $url -OutFile $tmpZip -UseBasicParsing

    if (Test-Path $extractRoot) { Remove-Item $extractRoot -Recurse -Force }
    Expand-Archive -Path $tmpZip -DestinationPath $extractRoot -Force
    Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue

    $innerDir = Join-Path $extractRoot "node-$nodeVer-win-$arch"
    if (-not (Test-Path (Join-Path $innerDir "node.exe"))) {
        throw "Downloaded Node.js archive did not contain node.exe at $innerDir"
    }
    if (Test-Path $vendorNodeDir) { Remove-Item $vendorNodeDir -Recurse -Force }
    Move-Item -Path $innerDir -Destination $vendorNodeDir
    Remove-Item $extractRoot -Recurse -Force -ErrorAction SilentlyContinue

    $env:PATH = "$vendorNodeDir;$env:PATH"
    Write-Host "Portable Node.js $nodeVer ready at $vendorNodeDir."
}

function Get-NpmExe {
    $cmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return (Get-Command npm).Source
}

function Get-TsxCliPath([string]$OfDir) {
    $pkgPath = Join-Path $OfDir "node_modules\tsx\package.json"
    if (Test-Path $pkgPath) {
        $pkg = Get-Content $pkgPath -Raw | ConvertFrom-Json
        $binRel = if ($pkg.bin -is [string]) { $pkg.bin } else { $pkg.bin.tsx }
        if ($binRel) {
            $full = [System.IO.Path]::GetFullPath((Join-Path (Split-Path $pkgPath -Parent) $binRel))
            if (Test-Path $full) { return $full }
        }
    }
    foreach ($rel in @("dist\cli.mjs", "dist\cli.cjs")) {
        $cand = Join-Path $OfDir "node_modules\tsx\$rel"
        if (Test-Path $cand) { return $cand }
    }
    throw "Could not find local 'tsx' CLI in $OfDir\node_modules\tsx. Run 'npm ci --ignore-scripts --engine-strict=false' in vendor\OpenFrontIO."
}

function Quote-Arg([string]$a) {
    if ($a -match '[\s"]') {
        return '"' + ($a -replace '"', '\"') + '"'
    }
    return $a
}

function Stop-ProcessTree([int]$ProcessId) {
    if ($ProcessId -le 0) { return }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue) {
            & taskkill.exe /PID $ProcessId /T /F 2>$null | Out-Null
        }
    } catch {
        # Already exited
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Test-HttpOk([string]$Url) {
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        return ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 300)
    } catch {
        return $false
    }
}
