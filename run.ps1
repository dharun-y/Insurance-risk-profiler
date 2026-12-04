<#
.SYNOPSIS
    Launcher script for Dynamic Insurance Risk Profiler Streamlit Application.
#>

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "         Live Dynamic Insurance Premium Risk Profiler                 " -ForegroundColor Green
Write-Host "              Enterprise InsurTech AI Application                     " -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

$VenvPython = Join-Path $ScriptDir "venv\Scripts\python.exe"

if (Test-Path $VenvPython) {
    Write-Host "[INFO] Starting Streamlit with virtual environment..." -ForegroundColor Yellow
    & "$ScriptDir\venv\Scripts\streamlit.exe" run "$ScriptDir\app.py"
} else {
    Write-Host "[ERROR] Virtual environment not found at $VenvPython" -ForegroundColor Red
    pause
}

