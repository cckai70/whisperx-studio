@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ============================================================
echo   WhisperX Studio · 一键环境安装脚本（免装 Python）
echo ============================================================
echo.

set "BASE_PY="

rem 1. Prefer project-local portable Python 3.12
if exist ".runtime\python\python.exe" (
    ".runtime\python\python.exe" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
    if not errorlevel 1 set "BASE_PY=%~dp0.runtime\python\python.exe"
)

rem 2. Otherwise auto-download portable Python 3.12
if not defined BASE_PY (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap_python.ps1"
    if not errorlevel 1 (
        if exist ".runtime\python\python.exe" set "BASE_PY=%~dp0.runtime\python\python.exe"
    )
)

rem 3. Offline fallback to real compatible system Python (excluding WindowsApps stub)
if not defined BASE_PY (
    for /f "delims=" %%i in ('where python 2^>nul') do (
        echo "%%i" | findstr /I /C:"WindowsApps" >nul
        if errorlevel 1 (
            "%%i" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
            if not errorlevel 1 (
                set "BASE_PY=%%i"
                goto :got_base_py
            )
        )
    )
)

:got_base_py
if not defined BASE_PY (
    echo [错误] 未能准备兼容的 Python 3.10 - 3.12 运行时，请检查网络连接后重试。
    pause
    exit /b 1
)

echo 使用 Python 运行时: %BASE_PY%
"%BASE_PY%" --version
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/6] 正在创建独立虚拟环境 ^(.venv^)...
    "%BASE_PY%" -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败！
        pause
        exit /b 1
    )
) else (
    ".venv\Scripts\python.exe" -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul
    if errorlevel 1 (
        echo [警告] 现有 .venv 的 Python 版本不兼容，正在重建 .venv...
        rmdir /s /q .venv
        "%BASE_PY%" -m venv .venv
        if errorlevel 1 (
            echo [错误] 重建虚拟环境失败！
            pause
            exit /b 1
        )
    ) else (
        echo [1/6] 检测到已有兼容虚拟环境 ^(.venv^)，跳过创建。
    )
)

set "VENV_PY=.venv\Scripts\python.exe"
set "PIP_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple"

echo.
echo [2/6] 正在升级 pip 与构建工具...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel -i "%PIP_MIRROR%"

echo.
echo [3/6] 正在检测 GPU 并安装 PyTorch ^& torchaudio ^& torchvision...
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo     未检测到 NVIDIA GPU，将安装 CPU 版本 PyTorch...
) else (
    echo     检测到 NVIDIA GPU，将安装 CUDA 12.6 版本 PyTorch（兼容 WhisperX 3.8+）...
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
)

"%VENV_PY%" -m pip install "torch~=2.8.0" "torchaudio~=2.8.0" "torchvision~=0.23.0" --index-url "%TORCH_INDEX%"
if errorlevel 1 (
    echo [错误] PyTorch 安装失败，请检查网络连接。
    pause
    exit /b 1
)

echo.
echo [4/6] 正在安装 WhisperX 及其依赖（保留已选 PyTorch 后端）...
"%VENV_PY%" -m pip install whisperx -i "%PIP_MIRROR%" --extra-index-url "%TORCH_INDEX%"
if errorlevel 1 (
    echo [错误] WhisperX 安装失败！
    pause
    exit /b 1
)

echo.
echo [5/6] 正在校验环境并预置离线 NLTK 分词数据（models\nltk_data\）...
"%VENV_PY%" -c "import torch, whisperx; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| WhisperX: OK')"
if errorlevel 1 (
    echo [错误] 环境校验失败，请检查上方日志。
    pause
    exit /b 1
)
"%VENV_PY%" align_worker.py --prepare-nltk

echo.
echo [6/6] 正在通过魔搭社区一并下载中文音素对齐模型至 models\align\zh\...
"%VENV_PY%" align_worker.py --download-align-only --language zh --download-source modelscope
if errorlevel 1 (
    echo [警告] 中文音素对齐模型下载未完成，可在网页内重新点击安装断点续传。
)

echo.
echo ============================================================
echo   安装成功！现在可以双击 start.bat 启动音文对齐工作台。
echo ============================================================
pause
