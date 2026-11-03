@echo off
REM Starts RadiScan: API on http://localhost:8000, dashboard on http://localhost:3000.
REM Double-click this file. Close the two black windows to stop it.
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
  echo Python environment .venv not found. Create it first: py -3.12 -m venv .venv
  pause
  exit /b 1
)

start "RadiScan API (port 8000)" cmd /k "call .venv\Scripts\activate.bat && uvicorn services.api.main:app --reload"
start "RadiScan dashboard (port 3000)" cmd /k "cd web && (if not exist node_modules npm install) && npm run dev"

echo Waiting for the servers to start...
timeout /t 15 /nobreak >nul
start "" http://localhost:3000
