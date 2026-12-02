@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PY_EXE="
set "PYW_EXE="

rem 1. Prefer project-local portable Python 3.12 (.runtime\python\)
if exist ".runtime\python\python.exe" (
    ".runtime\python\python.exe" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
    if not errorlevel 1 (
        set "PY_EXE=%~dp0.runtime\python\python.exe"
        if exist ".runtime\python\pythonw.exe" set "PYW_EXE=%~dp0.runtime\python\pythonw.exe"
        goto :launch
    )
)

rem 2. Reuse existing compatible .venv if already created by the user
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
    if not errorlevel 1 (
        set "PY_EXE=%~dp0.venv\Scripts\python.exe"
        if exist ".venv\Scripts\pythonw.exe" set "PYW_EXE=%~dp0.venv\Scripts\pythonw.exe"
        goto :launch
    )
)

rem 3. Auto-download portable Python 3.12 (truly zero-Python-install experience)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap_python.ps1"
if not errorlevel 1 (
    if exist ".runtime\python\python.exe" (
        set "PY_EXE=%~dp0.runtime\python\python.exe"
        if exist ".runtime\python\pythonw.exe" set "PYW_EXE=%~dp0.runtime\python\pythonw.exe"
        goto :launch
    )
)

rem 4. Offline fallback: check real compatible system Python (ignore WindowsApps store alias)
for /f "delims=" %%i in ('where python 2^>nul') do (
    echo "%%i" | findstr /I /C:"WindowsApps" >nul
    if errorlevel 1 (
        "%%i" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
        if not errorlevel 1 (
            set "PY_EXE=%%i"
            if exist "%%~dpipythonw.exe" set "PYW_EXE=%%~dpipythonw.exe"
            goto :launch
        )
    )
)

echo.
echo [错误] 无法准备 Python 3.10 - 3.12 运行时（自动下载失败且系统未检测到兼容版本）。
echo 请检查网络连接后重新双击 start.bat，或手动安装 Python 3.12 后重试。
pause
exit /b 1

:launch
if defined PYW_EXE (
    start "" "%PYW_EXE%" "%~dp0server.py" --host 127.0.0.1 --port 8765
) else (
    powershell -NoProfile -WindowStyle Hidden -Command "Start-Process -FilePath $env:PY_EXE -ArgumentList @('server.py', '--host', '127.0.0.1', '--port', '8765') -WorkingDirectory (Get-Location).Path -WindowStyle Hidden"
)
exit /b 0
