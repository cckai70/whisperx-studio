@echo off
cd /d "%~dp0"

where pythonw >nul 2>nul
if errorlevel 1 (
    powershell -NoProfile -WindowStyle Hidden -Command "Start-Process python -ArgumentList 'server.py --host 127.0.0.1 --port 8765' -WorkingDirectory '%~dp0' -WindowStyle Hidden"
) else (
    start "" pythonw server.py --host 127.0.0.1 --port 8765
)
exit /b 0
