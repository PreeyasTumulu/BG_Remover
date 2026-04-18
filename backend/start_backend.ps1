# start_backend.ps1 — SmartBG Remover Backend Startup Script

# 1. Determine the root directory
$RootPath = (Get-Item -Path ".." -ErrorAction SilentlyContinue).FullName
if (-not $RootPath) { $RootPath = $PSScriptRoot }

# 2. Check for the virtual environment
$VenvPath = Join-Path $RootPath "smartbg_env"
if (-not (Test-Path $VenvPath)) {
    Write-Host "Error: Virtual environment not found at $VenvPath" -ForegroundColor Red
    exit 1
}

# 3. Activate and run
Write-Host "Starting SmartBG Remover Backend on port 8000..." -ForegroundColor Cyan
& (Join-Path $VenvPath "Scripts\python.exe") -m uvicorn main:app --reload --port 8000
