# Dilly AI 2.0 — STRATOS one-click installer for Windows (PowerShell)
$ErrorActionPreference = "Stop"

$AppDir = if ($env:STRATOS_HOME) { $env:STRATOS_HOME } else { Join-Path $env:LOCALAPPDATA "DillyAI\Stratos" }
$WheelUrl = "https://dillion.dillonmay.com/dilly-ai/downloads/skydive_ollama-0.3.0-py3-none-any.whl"
$WithVoice = if ($env:STRATOS_VOICE) { $env:STRATOS_VOICE } else { "1" }

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  DILLY AI 2.0 - STRATOS (v0.3.0) Installer" -ForegroundColor White
Write-Host "  Desktop Computer-Use & Teaching Overlay Agent" -ForegroundColor Gray
Write-Host "==================================================" -ForegroundColor Cyan

$PythonCmd = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
if (-not (Test-Path $PythonCmd)) { $PythonCmd = Get-Command python -ErrorAction SilentlyContinue }
if (-not $PythonCmd) {
    Write-Error "Python 3.10+ is required. Install Python from https://python.org and re-run."
    exit 1
}

New-Item -ItemType Directory -Force -Path $AppDir | Out-Null
$VenvDir = Join-Path $AppDir ".venv"
$Pip = Join-Path $VenvDir "Scripts\pip.exe"
$StratosExe = Join-Path $VenvDir "Scripts\stratos.exe"

Write-Host "[1/3] Creating virtual environment in $VenvDir ..."
& $PythonCmd -m venv $VenvDir
if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed." }
& (Join-Path $VenvDir "Scripts\python.exe") -m pip install --upgrade pip | Out-Null

Write-Host "[2/3] Installing Dilly AI 2.0 - STRATOS ..."
$ScriptDir = if ($MyInvocation.MyCommand.Path) { Split-Path -Parent $MyInvocation.MyCommand.Path } else { $null }
$LocalWheel = if ($ScriptDir) { Get-ChildItem -Path $ScriptDir -Filter "skydive_ollama-*.whl" -ErrorAction SilentlyContinue | Select-Object -First 1 } else { $null }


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
if ($LASTEXITCODE -ne 0) { throw "Package installation failed." }

Write-Host "[3/3] Verifying installation ..."
& $StratosExe --version
if ($LASTEXITCODE -ne 0) { throw "Installation verification failed." }

# Add STRATOS to the current user's PATH for future terminals.
$ScriptsDir = Join-Path $VenvDir "Scripts"
$EnvKey = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey("Environment")
$UserPath = $EnvKey.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
$PathKind = if ($EnvKey.GetValueNames() -contains "Path") { $EnvKey.GetValueKind("Path") } else { [Microsoft.Win32.RegistryValueKind]::ExpandString }
$UserEntries = @($UserPath -split ";" | ForEach-Object { [Environment]::ExpandEnvironmentVariables($_.Trim()).TrimEnd("\") })
if ($UserEntries -notcontains $ScriptsDir.TrimEnd("\")) {
    $NewUserPath = if ([string]::IsNullOrWhiteSpace($UserPath)) { $ScriptsDir } else { $UserPath.TrimEnd(";") + ";" + $ScriptsDir }
    if (-not ("Dilly.StratosEnvironment" -as [type])) {
        Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; namespace Dilly { public static class StratosEnvironment { [DllImport("user32.dll", CharSet=CharSet.Unicode, SetLastError=true)] public static extern IntPtr SendMessageTimeout(IntPtr hWnd, uint msg, UIntPtr wParam, string lParam, uint flags, uint timeout, out UIntPtr result); } }'
    }
    $EnvKey.SetValue("Path", $NewUserPath, $PathKind)
    $Result = [UIntPtr]::Zero
    [void][Dilly.StratosEnvironment]::SendMessageTimeout([IntPtr]0xffff, 0x1A, [UIntPtr]::Zero, "Environment", 2, 5000, [ref]$Result)
}
$EnvKey.Close()
$ProcessEntries = @($env:Path -split ";" | ForEach-Object { [Environment]::ExpandEnvironmentVariables($_.Trim()).TrimEnd("\") })
if ($ProcessEntries -notcontains $ScriptsDir.TrimEnd("\")) {
    $env:Path = $env:Path.TrimEnd(";") + ";" + $ScriptsDir
}
Write-Host "STRATOS is on your user PATH. New terminals can run: stratos"


Write-Host ""
Write-Host "Installed Dilly AI 2.0 - STRATOS!" -ForegroundColor Green
Write-Host "Run with Ollama: & `"$StratosExe`""
Write-Host "Run with Devin:  & `"$StratosExe`" --provider devin"
