# Convenience script to launch both FastAPI (port 8000) and Streamlit (port 8501) on Windows.
# Usage: .\scripts\run_local.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (Test-Path "$Root\.venv\Scripts\python.exe") {
    $Python = "$Root\.venv\Scripts\python.exe"
} else {
    $Python = "python"
}

$env:API_BASE_URL = "http://127.0.0.1:8000"

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$Backend = Start-Process -FilePath $Python -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" -PassThru -NoNewWindow

try {
    Start-Sleep -Seconds 2
    Write-Host "Starting Streamlit frontend on http://127.0.0.1:8501 ..." -ForegroundColor Green
    & $Python -m streamlit run frontend/app.py --server.port 8501
} finally {
    if ($Backend -and -not $Backend.HasExited) {
        Write-Host "Stopping FastAPI backend..." -ForegroundColor Yellow
        Stop-Process -Id $Backend.Id -Force -ErrorAction SilentlyContinue
    }
}
