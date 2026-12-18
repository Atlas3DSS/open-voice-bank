@echo off
REM Open Voice Bank 1-Click Local Launcher (Windows)
REM Apache-2.0 AS-IS free software; not a medical device.
setlocal
cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
  echo Setting up local Python environment (first run only)...
  python -m venv .venv
  .venv\Scripts\pip.exe install --upgrade pip
  .venv\Scripts\pip.exe install -e ".[gpu]"
)

set BANK_DIR=%1
if "%BANK_DIR%"=="" set BANK_DIR=%CD%\my_voice_bank

if not exist "%BANK_DIR%\voice_bank.json" (
  echo No voice bank found at %BANK_DIR% yet.
  echo Place recordings in .\recordings and run:
  echo   .venv\Scripts\ovb.exe prepare --input-dir recordings --work-dir ds
  echo   .venv\Scripts\ovb.exe train --manifest ds\dataset_manifest.json --out-dir "%BANK_DIR%"
  pause
  exit /b 1
)

start "" http://127.0.0.1:8788
.venv\Scripts\ovb.exe serve --bank "%BANK_DIR%" --port 8788
