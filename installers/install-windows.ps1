# Dilly AI 2.0 — STRATOS one-click installer for Windows (PowerShell)
$ErrorActionPreference = "Stop"

$AppDir = if ($env:STRATOS_HOME) { $env:STRATOS_HOME } else { Join-Path $env:LOCALAPPDATA "DillyAI\Stratos" }
$WheelUrl = "https://github.com/the-real-dilly/skydive-ollama/releases/download/v0.2.0/skydive_ollama-0.2.0-py3-none-any.whl"
$WithVoice = if ($env:STRATOS_VOICE) { $env:STRATOS_VOICE } else { "1" }

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  DILLY AI 2.0 - STRATOS (v0.2.0) Installer" -ForegroundColor White
Write-Host "  Desktop Computer-Use & Teaching Overlay Agent" -ForegroundColor Gray
Write-Host "==================================================" -ForegroundColor Cyan

$PythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PythonCmd) {
    Write-Error "Python 3.10+ is required. Install Python from https://python.org and re-run."
    exit 1
}

New-Item -ItemType Directory -Force -Path $AppDir | Out-Null
$VenvDir = Join-Path $AppDir ".venv"
$Pip = Join-Path $VenvDir "Scripts\pip.exe"
$StratosExe = Join-Path $VenvDir "Scripts\stratos.exe"

Write-Host "[1/3] Creating virtual environment in $VenvDir ..."
& python -m venv $VenvDir
& $Pip install --upgrade pip | Out-Null

Write-Host "[2/3] Installing Dilly AI 2.0 - STRATOS ..."
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$LocalWheel = Get-ChildItem -Path $ScriptDir -Filter "skydive_ollama-*.whl" -ErrorAction SilentlyContinue | Select-Object -First 1

if ($LocalWheel) {
    if ($WithVoice -eq "1") {
        & $Pip install "$($LocalWheel.FullName)[voice]"
    } else {
        & $Pip install "$($LocalWheel.FullName)"
    }
} else {
    if ($WithVoice -eq "1") {
        & $Pip install $WheelUrl faster-whisper sounddevice
    } else {
        & $Pip install $WheelUrl
    }
}

Write-Host "[3/3] Verifying installation ..."
& $StratosExe --version

Write-Host ""
Write-Host "Installed Dilly AI 2.0 - STRATOS!" -ForegroundColor Green
Write-Host "Run with Ollama:    & `"$StratosExe`""
Write-Host "Run with Devin-Fed: & `"$StratosExe`" --provider devin-fed"
