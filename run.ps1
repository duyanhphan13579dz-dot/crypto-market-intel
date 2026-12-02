<#
.SYNOPSIS
    Windows PowerShell launcher for Local Crypto Market Intelligence.
    Checks/creates .venv, installs dependencies if needed, runs doctor, and starts localhost server.
    Does NOT auto-trigger any scan on startup.
#>
[CmdletBinding()]
param(
    [switch]$NoBrowser,
    [string]$HostAddress = "",
    [int]$Port = 0
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "===================================================================" -ForegroundColor Cyan
Write-Host "  Local Crypto Market Intelligence - Windows PowerShell Launcher" -ForegroundColor Cyan
Write-Host "===================================================================" -ForegroundColor Cyan

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
        Write-Host "[ERROR] Python 3.10+ not found in PATH." -ForegroundColor Red
        Write-Host "Install Python 3.10+ from https://www.python.org/downloads/ and check 'Add python.exe to PATH'."
        exit 1
    }
    Write-Host "[INFO] Creating .venv..." -ForegroundColor Yellow
    python -m venv .venv
    Write-Host "[INFO] Installing dependencies from requirements.txt..." -ForegroundColor Yellow
    & $venvPython -m pip install -r requirements.txt
}

& $venvPython -c "import fastapi, uvicorn, google.genai" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[INFO] Missing packages in .venv. Installing from requirements.txt..." -ForegroundColor Yellow
    & $venvPython -m pip install -r requirements.txt
}

if (-not (Test-Path (Join-Path $PSScriptRoot ".env"))) {
    Write-Host "[WARN] File .env not found. Copy .env.example to .env and add GEMINI_API_KEY for live analysis." -ForegroundColor Yellow
}

Write-Host "`n[1/2] Running system diagnostics (doctor)..." -ForegroundColor Cyan
& $venvPython -m app.cli doctor

$serveArgs = @("-m", "app.cli", "serve")
if (-not $NoBrowser) { $serveArgs += "--open" }
if ($HostAddress) { $serveArgs += @("--host", $HostAddress) }
if ($Port -gt 0) { $serveArgs += @("--port", "$Port") }

Write-Host "`n[2/2] Starting Local Web App (no automatic background scan)..." -ForegroundColor Cyan
& $venvPython @serveArgs
