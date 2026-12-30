<#
upload-to-rk3588.ps1 -- package and upload Mindshuttle BCI Assistant to the RK3588.

Run this on Windows (the board must be reachable on the LAN).

WHY THIS FILE IS ASCII-ONLY:
    Windows PowerShell 5.1 decodes a .ps1 file as the system ANSI codepage
    unless the file starts with a UTF-8 BOM. A UTF-8-without-BOM file full of
    Chinese characters therefore gets mojibake'd, which swallows string
    terminators and makes the whole script fail to parse. Keeping this file
    pure ASCII removes the dependency on encoding entirely.
    (The .sh scripts are unaffected: Linux reads UTF-8 natively.)

WHAT IS UPLOADED  (*.py *.yaml *.json *.txt  deploy/  memory/  models/)
WHAT IS NOT       .venv/ (that is the Windows virtualenv; the board rebuilds
                  with conda), __pycache__/, *.pyc, and any local secret file
                  -- the board must be given its own separate configuration.

USAGE:
    pwsh -File deploy\upload-to-rk3588.ps1 -DryRun
        Stage only, no network. Use this to check exactly what would be sent.

    pwsh -File deploy\upload-to-rk3588.ps1 -BoardHost 192.168.1.50 -BoardUser cat
    pwsh -File deploy\upload-to-rk3588.ps1 -BoardHost 192.168.1.50 -BoardUser cat -Port 22 -RemoteDir /home/cat

After the upload finishes, run on the board what the script prints at the end.
#>
param(
    [string]$BoardHost = "",
    [string]$BoardUser = "cat",
    [string]$RemoteDir = "/home/cat",
    [string]$Port = "22",
    [string]$PackageName = "Mindshuttle_bci_Asstent",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if (-not $DryRun -and [string]::IsNullOrWhiteSpace($BoardHost)) {
    throw "Missing -BoardHost. Use: -BoardHost <board-ip> -BoardUser cat  (or -DryRun to stage only)"
}

$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProgramDir = Split-Path -Parent $ScriptDir

Write-Host "=== source directory ===" -ForegroundColor Cyan
Write-Host "  $ProgramDir"

foreach ($required in @("BCI_Assistent.py", "device.py", "workflows.yaml")) {
    $p = Join-Path $ProgramDir $required
    if (-not (Test-Path $p)) { throw "Not found: $p  (is this the program directory?)" }
}

# ---- 1. build a clean staging tree --------------------------------------
$StageRoot = Join-Path $env:TEMP "bci_upload"
$Stage     = Join-Path $StageRoot $PackageName
if (Test-Path $Stage) { Remove-Item $Stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

Copy-Item "$ProgramDir\*.py"   $Stage -Force
Copy-Item "$ProgramDir\*.yaml" $Stage -Force
Copy-Item "$ProgramDir\*.json" $Stage -Force
Copy-Item "$ProgramDir\*.txt"  $Stage -Force
foreach ($sub in @("deploy", "memory", "models")) {
    $src = Join-Path $ProgramDir $sub
    if (Test-Path $src) { Copy-Item $src $Stage -Recurse -Force }
}

# strip build artefacts -- they must never travel
Get-ChildItem $Stage -Recurse -Directory -Filter "__pycache__" |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem $Stage -Recurse -File -Include *.pyc |
    Remove-Item -Force -ErrorAction SilentlyContinue

$files  = Get-ChildItem $Stage -Recurse -File
$sizeMb = [math]::Round((($files | Measure-Object -Property Length -Sum).Sum / 1MB), 2)

Write-Host "=== staged content ===" -ForegroundColor Cyan
Write-Host ("  {0} files, {1} MB" -f $files.Count, $sizeMb)
Get-ChildItem $Stage | Select-Object -ExpandProperty Name | ForEach-Object { Write-Host "    $_" }

# ---- 2. upload (or stop here) -------------------------------------------
if ($DryRun) {
    Write-Host ""
    Write-Host "=== -DryRun: staging only, nothing was sent ===" -ForegroundColor Yellow
    Write-Host "  staging path: $Stage"
    Write-Host "  Re-run without -DryRun to upload."
    exit 0
}

$Target = "${BoardUser}@${BoardHost}"

Write-Host "=== create remote directory ===" -ForegroundColor Cyan
& ssh -p $Port $Target "mkdir -p '$RemoteDir'"
if ($LASTEXITCODE -ne 0) { throw "ssh failed -- is the board reachable and is sshd running?" }

Write-Host "=== scp upload (no .venv, so this is small) ===" -ForegroundColor Cyan
& scp -P $Port -r $Stage "${Target}:${RemoteDir}/"
if ($LASTEXITCODE -ne 0) { throw "scp failed" }

# ---- 3. next steps -------------------------------------------------------
$RemotePath = "$RemoteDir/$PackageName"
Write-Host ""
Write-Host "=== upload complete ===" -ForegroundColor Green
Write-Host "Now run on the board:"
Write-Host ""
Write-Host "  ssh -p $Port $Target"
Write-Host "  cd $RemotePath"
Write-Host "  sed -i 's/\r`$//' deploy/*.sh && chmod +x deploy/*.sh"
Write-Host "  ./deploy/install-linux.sh --clone-from bci"
Write-Host "  ./deploy/run-agent.sh --check"
Write-Host ""
Write-Host "Notes:"
Write-Host "  - The board needs its own API key configuration; it is never uploaded."
Write-Host "  - BHB-EEG Station must already be listening on port 8001."
