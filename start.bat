@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PY_EXE="
set "PYW_EXE="

rem 1. Prefer project-local portable Python 3.12
if exist "%~dp0.runtime\python\python.exe" (
    call :check_py "%~dp0.runtime\python\python.exe"
    if not errorlevel 1 (
        set "PY_EXE=%~dp0.runtime\python\python.exe"
        if exist "%~dp0.runtime\python\pythonw.exe" set "PYW_EXE=%~dp0.runtime\python\pythonw.exe"
        goto :launch
    )
)

rem 2. Reuse existing compatible .venv if already created
if exist "%~dp0.venv\Scripts\python.exe" (
    call :check_py "%~dp0.venv\Scripts\python.exe"
    if not errorlevel 1 (
        set "PY_EXE=%~dp0.venv\Scripts\python.exe"
        if exist "%~dp0.venv\Scripts\pythonw.exe" set "PYW_EXE=%~dp0.venv\Scripts\pythonw.exe"
        goto :launch
    )
)

rem 3. Auto-download portable Python 3.12
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap_python.ps1"
if exist "%~dp0.runtime\python\python.exe" (
    call :check_py "%~dp0.runtime\python\python.exe"
    if not errorlevel 1 (
        set "PY_EXE=%~dp0.runtime\python\python.exe"
        if exist "%~dp0.runtime\python\pythonw.exe" set "PYW_EXE=%~dp0.runtime\python\pythonw.exe"
        goto :launch
    )
)

rem 4. Offline fallback: check real compatible system Python
for /f "delims=" %%i in ('where python 2^>nul') do (
    echo "%%i" | findstr /I /C:"WindowsApps" >nul
    if errorlevel 1 (
        call :check_py "%%i"
        if not errorlevel 1 (
            set "PY_EXE=%%i"
            if exist "%%~dpipythonw.exe" set "PYW_EXE=%%~dpipythonw.exe"
            goto :launch
        )
    )
)

echo.
echo [错误] 无法准备 Python 3.10 - 3.12 运行时，自动下载失败且系统未检测到兼容版本。
echo 请检查网络连接后重新双击 start.bat，或手动安装 Python 3.12 后重试。
pause
exit /b 1

:check_py
"%~1" -c "import sys; assert sys.version_info.major == 3 and 10 <= sys.version_info.minor <= 12" >nul 2>nul
exit /b %errorlevel%

:launch
if defined PYW_EXE (
    start "" "%PYW_EXE%" "%~dp0server.py" --host 127.0.0.1 --port 8765
    exit /b 0
)
powershell -NoProfile -WindowStyle Hidden -Command "Start-Process -FilePath $env:PY_EXE -ArgumentList @('server.py', '--host', '127.0.0.1', '--port', '8765') -WorkingDirectory (Get-Location).Path -WindowStyle Hidden"
exit /b 0
