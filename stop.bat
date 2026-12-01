@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if exist ".server.pid" (
    set /p SERVER_PID=<".server.pid"
    if defined SERVER_PID (
        taskkill /F /T /PID !SERVER_PID! >nul 2>nul
    )
    del /f /q ".server.pid" >nul 2>nul
)

for /f "tokens=5" %%a in ('netstat -ano ^| findstr /R /C:":8765 .*LISTENING"') do (
    if not "%%a"=="0" (
        taskkill /F /T /PID %%a >nul 2>nul
    )
)

exit /b 0
