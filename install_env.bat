@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ============================================================
echo   WhisperX 音文对齐工作台 - 一键环境安装脚本
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10 - 3.12 并添加到系统 PATH。
    pause
    exit /b 1
)

python --version
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] 正在创建独立虚拟环境 (.venv)...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败！
        pause
        exit /b 1
    )
) else (
    echo [1/4] 检测到已有虚拟环境 (.venv)，跳过创建。
)

set "VENV_PY=.venv\Scripts\python.exe"
set "PIP_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple"

echo.
echo [2/4] 正在升级 pip 与构建工具...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel -i "%PIP_MIRROR%"

echo.
echo [3/4] 正在检测 GPU 并安装 PyTorch ^& torchaudio...
nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo     未检测到 NVIDIA GPU，将安装 CPU 版本 PyTorch...
    "%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
) else (
    echo     检测到 NVIDIA GPU，将安装 CUDA 12.1 版本 PyTorch...
    "%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
)

if errorlevel 1 (
    echo [错误] PyTorch 安装失败，请检查网络连接。
    pause
    exit /b 1
)

echo.
echo [4/4] 正在安装 WhisperX 及其依赖...
"%VENV_PY%" -m pip install whisperx -i "%PIP_MIRROR%"
if errorlevel 1 (
    echo [错误] WhisperX 安装失败！
    pause
    exit /b 1
)

echo.
echo 正在校验安装结果...
"%VENV_PY%" -c "import torch, whisperx; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| WhisperX: OK')"
if errorlevel 1 (
    echo [错误] 环境校验失败，请检查上方日志。
    pause
    exit /b 1
)

echo.
echo [5/5] 正在通过魔搭社区一并下载中文音素对齐模型至 models\align\zh\...
"%VENV_PY%" align_worker.py --download-align-only --language zh --download-source modelscope
if errorlevel 1 (
    echo [警告] 中文音素对齐模型下载未完成，可在网页内重新点击安装断点续传。
)

echo.
echo ============================================================
echo   安装成功！现在可以双击 start.bat 启动音文对齐工作台。
echo ============================================================
pause
