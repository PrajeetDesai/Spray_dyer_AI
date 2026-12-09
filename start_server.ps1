$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "Starting SDP1 Spray Dryer AI Server on http://127.0.0.1:8000 ..."
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
