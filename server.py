"""Zero-dependency HTTP backend for WhisperX Audio-Text Alignment Studio.

Uses Python standard library only so the web UI can launch immediately—even before
WhisperX is installed—and guide the user through one-click environment installation.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from model_config import (
    ALIGN_MODEL_DIR,
    ALLOWED_PIP_MIRRORS,
    BASE_DIR,
    MODEL_TIER_IDS,
    MODEL_TIERS,
    OUTPUTS_DIR,
    RUNTIME_PYTHON_DIR,
    SUPPORTED_LANGUAGES,
    TORCH_INDEX_MAP,
    UPLOADS_DIR,
    VENV_DIR,
    WEB_DIR,
    ensure_directories,
    inspect_align_models,
    inspect_model_dir,
)
from text_splitter import DEFAULT_MAX_CHARS, split_reference_sentences

# Register common media MIME types explicitly for Windows
mimetypes.add_type("audio/mpeg", ".mp3")
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("audio/wav", ".wav")
mimetypes.add_type("audio/mp4", ".m4a")
mimetypes.add_type("audio/flac", ".flac")
mimetypes.add_type("audio/ogg", ".ogg")
mimetypes.add_type("video/webm", ".webm")

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".avi"}
ALLOWED_MEDIA_EXTS = AUDIO_EXTS | VIDEO_EXTS


class JobState:
    """Thread-safe container for a background job and its SSE event log."""

    def __init__(self, job_id: str, kind: str) -> None:
        self.job_id = job_id
        self.kind = kind
        self.status = "running"  # running | done | error | cancelled
        self.events: list[dict[str, Any]] = []
        self.result: dict[str, Any] | None = None
        self.process: subprocess.Popen[str] | None = None
        self.cond = threading.Condition()

    def push(self, event_type: str, data: dict[str, Any]) -> None:
        with self.cond:
            self.events.append({"event": event_type, "data": data, "ts": time.time()})
            self.cond.notify_all()

    def finish(self, status: str, result: dict[str, Any] | None = None) -> None:
        with self.cond:
            self.status = status
            if result is not None:
                self.result = result
            self.cond.notify_all()


JOBS: dict[str, JobState] = {}
MEDIA_REGISTRY: dict[str, dict[str, Any]] = {}
ENV_CACHE_LOCK = threading.Lock()
ENV_PROBE_CACHE: dict[str, Any] = {"ts": 0.0, "key": None, "data": None}
ENV_CACHE_TTL = 60.0
INSTALL_LOCK = threading.Lock()
ACTIVE_INSTALL_JOB_ID: str | None = None
WORKER_LOCK = threading.Lock()
ACTIVE_WORKER_JOB_ID: str | None = None
PID_FILE = BASE_DIR / ".server.pid"
LOG_FILE = BASE_DIR / "server.log"
HISTORY_FILE = OUTPUTS_DIR / "history.json"
HISTORY_LOCK = threading.Lock()
SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
MIN_PYTHON_VERSION = (3, 10)
MAX_PYTHON_VERSION = (3, 12)
SUPPORTED_PYTHON_LABEL = "Python 3.10 – 3.12"
MEDIA_ID_RE = re.compile(r"^[a-f0-9]{12}$")
RECORD_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
LANG_CODE_RE = re.compile(r"^[a-z]{2,5}$")


def invalidate_env_cache() -> None:
    with ENV_CACHE_LOCK:
        ENV_PROBE_CACHE["ts"] = 0.0
        ENV_PROBE_CACHE["key"] = None
        ENV_PROBE_CACHE["data"] = None


def prune_finished_jobs(max_keep: int = 50) -> None:
    if len(JOBS) <= max_keep:
        return
    removable = [jid for jid, j in JOBS.items() if j.status != "running"]
    for jid in removable[: max(0, len(JOBS) - max_keep)]:
        JOBS.pop(jid, None)


def terminate_process_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=5,
                check=False,
                creationflags=SUBPROCESS_FLAGS,
            )
        else:
            proc.terminate()
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass


def get_base_python() -> Path:
    """Return the preferred CLI Python interpreter for creating .venv."""
    if os.name == "nt":
        runtime_py = RUNTIME_PYTHON_DIR / "python.exe"
        if runtime_py.is_file():
            return runtime_py
        cur = Path(sys.executable)
        if cur.name.lower() == "pythonw.exe":
            sibling = cur.with_name("python.exe")
            if sibling.is_file():
                return sibling
        return cur
    runtime_py = RUNTIME_PYTHON_DIR / "bin" / "python3"
    if runtime_py.is_file():
        return runtime_py
    return Path(sys.executable)


def evaluate_python_version(version_info: tuple[int, ...] | list[int] | None) -> dict[str, Any]:
    """Check whether a Python version tuple is within the WhisperX supported range (3.10 – 3.12)."""
    if not version_info or len(version_info) < 2:
        return {
            "version": "未知",
            "compatible": False,
            "status": "unknown",
            "recommended": SUPPORTED_PYTHON_LABEL,
            "warning": f"未能识别当前 Python 版本，WhisperX 需要 {SUPPORTED_PYTHON_LABEL}（推荐 3.11 或 3.12）。",
        }
    major, minor = int(version_info[0]), int(version_info[1])
    micro = int(version_info[2]) if len(version_info) >= 3 else 0
    ver_str = f"{major}.{minor}.{micro}"
    pair = (major, minor)
    if pair < MIN_PYTHON_VERSION:
        return {
            "version": ver_str,
            "compatible": False,
            "status": "too_old",
            "recommended": SUPPORTED_PYTHON_LABEL,
            "warning": (
                f"当前 Python 版本为 {ver_str}，版本过低不兼容 WhisperX（要求 {SUPPORTED_PYTHON_LABEL}）。"
                "请安装 Python 3.11 或 3.12 并添加到系统 PATH 后重新启动。"
            ),
        }
    if pair > MAX_PYTHON_VERSION:
        return {
            "version": ver_str,
            "compatible": False,
            "status": "too_new",
            "recommended": SUPPORTED_PYTHON_LABEL,
            "warning": (
                f"当前 Python 版本为 {ver_str}，版本过高可能导致 PyTorch / WhisperX 依赖不兼容"
                f"（推荐 {SUPPORTED_PYTHON_LABEL}）。建议安装 Python 3.11 或 3.12 后重新创建环境。"
            ),
        }
    return {
        "version": ver_str,
        "compatible": True,
        "status": "ok",
        "recommended": SUPPORTED_PYTHON_LABEL,
        "warning": "",
    }


def get_venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def detect_nvidia_gpu() -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
            creationflags=SUBPROCESS_FLAGS,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0].strip()
            return True, first_line
    except Exception:
        pass
    return False, ""


def probe_python_whisperx(python_exe: Path) -> dict[str, Any]:
    """Check if a given Python interpreter has torch and whisperx installed."""
    if not python_exe.exists():
        return {"ready": False}
    probe_code = (
        "import json, sys\n"
        "v = list(sys.version_info[:3])\n"
        "out = {\n"
        "    'ready': False, 'torch': None, 'whisperx': None, 'cuda': False,\n"
        "    'python': sys.executable,\n"
        "    'python_version': '.'.join(str(x) for x in v),\n"
        "    'python_version_info': v,\n"
        "}\n"
        "try:\n"
        "    import torch\n"
        "    out['torch'] = getattr(torch, '__version__', 'unknown')\n"
        "    out['cuda'] = bool(torch.cuda.is_available())\n"
        "except Exception as e:\n"
        "    out['torch_error'] = str(e)\n"
        "try:\n"
        "    import whisperx\n"
        "    out['whisperx'] = getattr(whisperx, '__version__', 'installed')\n"
        "    out['ready'] = True\n"
        "except Exception as e:\n"
        "    out['whisperx_error'] = str(e)\n"
        "print(json.dumps(out))\n"
    )
    try:
        proc = subprocess.run(
            [str(python_exe), "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
            creationflags=SUBPROCESS_FLAGS,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            return json.loads(lines[-1])
    except Exception as exc:
        return {"ready": False, "error": str(exc)}
    return {"ready": False}


def _get_cached_probe(force_refresh: bool = False) -> tuple[dict[str, Any], str | None, bool, str]:
    """Return cached (info, source, has_gpu, gpu_name) to avoid spawning torch/whisperx on every request."""
    venv_py = get_venv_python()
    venv_mtime = 0.0
    if venv_py.exists():
        try:
            venv_mtime = venv_py.stat().st_mtime
        except OSError:
            pass
    cache_key = (venv_py.exists(), round(venv_mtime, 2))
    now = time.monotonic()

    with ENV_CACHE_LOCK:
        if (
            not force_refresh
            and ENV_PROBE_CACHE["data"] is not None
            and ENV_PROBE_CACHE["key"] == cache_key
            and (now - ENV_PROBE_CACHE["ts"]) < ENV_CACHE_TTL
        ):
            return ENV_PROBE_CACHE["data"]

    has_gpu, gpu_name = detect_nvidia_gpu()
    info = probe_python_whisperx(venv_py)
    source = "venv" if info.get("ready") else None

    # Fallback: check current Python interpreter if .venv isn't ready yet
    if not info.get("ready"):
        sys_info = probe_python_whisperx(get_base_python())
        if sys_info.get("ready"):
            info = sys_info
            source = "system"

    result = (info, source, has_gpu, gpu_name)
    with ENV_CACHE_LOCK:
        ENV_PROBE_CACHE["ts"] = time.monotonic()
        ENV_PROBE_CACHE["key"] = cache_key
        ENV_PROBE_CACHE["data"] = result
    return result


def get_env_status(force_refresh: bool = False) -> dict[str, Any]:
    global ACTIVE_INSTALL_JOB_ID
    venv_py = get_venv_python()
    ffmpeg_path = shutil.which("ffmpeg")
    info, source, has_gpu, gpu_name = _get_cached_probe(force_refresh=force_refresh)

    installing = False
    if ACTIVE_INSTALL_JOB_ID and ACTIVE_INSTALL_JOB_ID in JOBS:
        installing = JOBS[ACTIVE_INSTALL_JOB_ID].status == "running"
        if not installing:
            ACTIVE_INSTALL_JOB_ID = None

    host_py_compat = evaluate_python_version(tuple(sys.version_info[:3]))
    active_py_ver_info = info.get("python_version_info")
    if active_py_ver_info:
        py_compat = evaluate_python_version(active_py_ver_info)
    else:
        py_compat = host_py_compat

    runtime_py = RUNTIME_PYTHON_DIR / ("python.exe" if os.name == "nt" else "bin/python3")

    return {
        "ready": bool(info.get("ready")),
        "source": source,
        "runtime_managed": runtime_py.is_file(),
        "python_path": info.get("python") or str(venv_py if venv_py.exists() else get_base_python()),
        "python_version": py_compat["version"],
        "python_compatible": py_compat["compatible"],
        "python_compat_status": py_compat["status"],
        "python_recommended": py_compat["recommended"],
        "python_warning": py_compat["warning"],
        "host_python_version": host_py_compat["version"],
        "host_python_compatible": host_py_compat["compatible"],
        "venv_exists": venv_py.exists(),
        "torch_version": info.get("torch"),
        "whisperx_version": info.get("whisperx"),
        "cuda_available": bool(info.get("cuda")),
        "nvidia_gpu_detected": has_gpu,
        "gpu_name": gpu_name,
        "ffmpeg_available": bool(ffmpeg_path),
        "ffmpeg_path": ffmpeg_path or "",
        "align_models": inspect_align_models(),
        "installing": installing,
        "install_job_id": ACTIVE_INSTALL_JOB_ID,
    }


def resolve_worker_python() -> Path | None:
    info, source, _, _ = _get_cached_probe(force_refresh=False)
    if info.get("ready"):
        if source == "venv":
            venv_py = get_venv_python()
            if venv_py.exists():
                return venv_py
        py_path = info.get("python")
        if py_path and Path(py_path).exists():
            return Path(py_path)
    # One fresh check in case .venv was created externally
    info, source, _, _ = _get_cached_probe(force_refresh=True)
    if info.get("ready"):
        return get_venv_python() if source == "venv" else get_base_python()
    return None


def run_install_worker(job: JobState, device_mode: str, pip_mirror: str, align_lang: str = "zh") -> None:
    """Create .venv, install PyTorch + WhisperX, prepare NLTK, and download the alignment model."""
    global ACTIVE_INSTALL_JOB_ID
    try:
        base_py = get_base_python()
        venv_py = get_venv_python()
        target_py_compat = (
            evaluate_python_version(probe_python_whisperx(venv_py).get("python_version_info"))
            if venv_py.exists()
            else evaluate_python_version(tuple(sys.version_info[:3]))
        )
        if target_py_compat["compatible"]:
            job.push("log", {"message": f"检测到 Python {target_py_compat['version']}（兼容 {SUPPORTED_PYTHON_LABEL}）。"})
        else:
            job.push("log", {"message": f"[警告] {target_py_compat['warning']}"})

        if device_mode == "auto":
            has_gpu, gpu_name = detect_nvidia_gpu()
            if has_gpu:
                device_mode = "cuda126"
                job.push("log", {"message": f"检测到 NVIDIA GPU ({gpu_name})，将安装 CUDA 12.6 版本 PyTorch（兼容 WhisperX 3.8+）。"})
            else:
                device_mode = "cpu"
                job.push("log", {"message": "未检测到 NVIDIA GPU，将安装 CPU 优化版本 PyTorch。"})
        elif device_mode in {"cuda118", "cuda121", "cuda124"}:
            job.push("log", {"message": f"[提示] 当前选择了 {device_mode}；WhisperX 3.8+ 需要 PyTorch 2.8+，推荐选择 CUDA 12.6 或 CUDA 12.8 以避免被回退为 CPU 版本。"})

        # Step 1: Create virtual environment
        if not venv_py.exists():
            job.push("progress", {"percent": 10, "stage": "venv", "message": f"正在创建独立虚拟环境: {VENV_DIR}"})
            proc = subprocess.Popen(
                [str(base_py), "-m", "venv", str(VENV_DIR)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=SUBPROCESS_FLAGS,
            )
            job.process = proc
            for line in proc.stdout or []:
                if line.strip():
                    job.push("log", {"message": line.rstrip()})
            if proc.wait() != 0:
                raise RuntimeError("创建 Python 虚拟环境 (.venv) 失败。")
        else:
            job.push("progress", {"percent": 15, "stage": "venv", "message": "检测到已有 .venv 虚拟环境，跳过创建。"})

        pip_base = [str(venv_py), "-m", "pip", "install", "--upgrade"]
        mirror_args = ["-i", pip_mirror] if pip_mirror else []

        def run_pip(step_pct: int, stage: str, title: str, args: list[str]) -> None:
            job.push("progress", {"percent": step_pct, "stage": stage, "message": title})
            job.push("log", {"message": f"> {' '.join(args)}"})
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
            proc = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=SUBPROCESS_FLAGS,
            )
            job.process = proc
            for line in proc.stdout or []:
                cleaned = line.rstrip()
                if cleaned:
                    job.push("log", {"message": cleaned})
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"{title} 失败（退出码 {rc}）。")

        # Step 2: Upgrade pip/wheel
        run_pip(22, "pip", "正在升级 pip 与基础构建工具...", pip_base + ["pip", "setuptools", "wheel"] + mirror_args)

        # Step 3: Install PyTorch + torchaudio + torchvision matching WhisperX 3.8+ (torch~=2.8.0)
        torch_index = TORCH_INDEX_MAP.get(device_mode, TORCH_INDEX_MAP["cpu"])
        torch_pkgs = (
            ["torch~=2.8.0", "torchaudio~=2.8.0", "torchvision~=0.23.0"]
            if device_mode in {"cpu", "cuda126", "cuda128"}
            else ["torch", "torchaudio", "torchvision"]
        )
        run_pip(
            42,
            "torch",
            f"正在安装 PyTorch / torchaudio / torchvision ({device_mode})...",
            [str(venv_py), "-m", "pip", "install", *torch_pkgs, "--index-url", torch_index],
        )

        # Step 4: Install WhisperX while keeping the selected PyTorch index so CUDA wheels aren't overwritten by CPU PyPI wheels
        run_pip(
            66,
            "whisperx",
            "正在安装 WhisperX 及其依赖（faster-whisper / ctranslate2 / transformers 等）...",
            [str(venv_py), "-m", "pip", "install", "whisperx"] + mirror_args + ["--extra-index-url", torch_index],
        )

        # Step 5: Verify WhisperX & prepare offline NLTK punkt_tab data
        job.push("progress", {"percent": 74, "stage": "verify", "message": "正在校验 WhisperX 运行环境..."})
        invalidate_env_cache()
        check = probe_python_whisperx(venv_py)
        if not check.get("ready"):
            raise RuntimeError(f"安装完成但导入 WhisperX 失败: {check.get('whisperx_error', '未知错误')}")

        job.push("progress", {"percent": 76, "stage": "nltk", "message": "正在预置离线分词数据 (NLTK punkt_tab)..."})
        nltk_env = os.environ.copy()
        nltk_env["PYTHONUTF8"] = "1"
        nltk_env["PYTHONIOENCODING"] = "utf-8"
        nltk_proc = subprocess.Popen(
            [str(venv_py), str(BASE_DIR / "align_worker.py"), "--prepare-nltk"],
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=nltk_env,
            creationflags=SUBPROCESS_FLAGS,
        )
        job.process = nltk_proc
        for line in nltk_proc.stdout or []:
            cleaned = line.rstrip("\r\n")
            if cleaned.startswith("__PROGRESS__:"):
                try:
                    payload = json.loads(cleaned[len("__PROGRESS__:"):])
                    if payload.get("event") == "log" and payload.get("message"):
                        job.push("log", {"message": payload["message"]})
                except json.JSONDecodeError:
                    pass
        nltk_proc.wait()

        # Step 6: Download alignment model together with environment
        if align_lang and align_lang != "none":
            job.push(
                "progress",
                {
                    "percent": 78,
                    "stage": "align_model",
                    "message": f"正在通过魔搭社区一并下载 [{align_lang}] 音素对齐模型至 models/align/{align_lang}/...",
                },
            )
            align_cmd = [
                str(venv_py),
                str(BASE_DIR / "align_worker.py"),
                "--download-align-only",
                "--language",
                align_lang,
                "--download-source",
                "modelscope",
            ]
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.Popen(
                align_cmd,
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=SUBPROCESS_FLAGS,
            )
            job.process = proc
            for line in proc.stdout or []:
                cleaned = line.rstrip("\r\n")
                if not cleaned:
                    continue
                if cleaned.startswith("__PROGRESS__:"):
                    try:
                        payload = json.loads(cleaned[len("__PROGRESS__:"):])
                        ev = payload.pop("event", "log")
                        if ev == "progress":
                            # Map worker progress 0..100 into install progress 78..98
                            raw_pct = float(payload.get("percent", 50))
                            mapped_pct = min(98, max(78, int(78 + raw_pct * 0.2)))
                            job.push("progress", {"percent": mapped_pct, "stage": "align_model", "message": payload.get("message", "")})
                        elif ev == "log":
                            job.push("log", payload)
                        elif ev == "error":
                            job.push("log", {"message": f"[对齐模型错误] {payload.get('message', '')}"})
                    except json.JSONDecodeError:
                        job.push("log", {"message": cleaned})
                else:
                    job.push("log", {"message": cleaned})
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"下载 [{align_lang}] 音素对齐模型失败（退出码 {rc}），可稍后重新点击安装断点续传。")

        fresh_env = get_env_status(force_refresh=True)
        job.push(
            "progress",
            {
                "percent": 100,
                "stage": "done",
                "message": f"WhisperX 环境与对齐模型安装完成！PyTorch {check.get('torch')} | CUDA: {check.get('cuda')}",
            },
        )
        job.push("done", {"env": fresh_env})
        job.finish("done", result={"env": fresh_env})
    except Exception as exc:
        if job.status != "cancelled":
            job.push("error", {"message": str(exc)})
            job.finish("error")
    finally:
        job.process = None
        ACTIVE_INSTALL_JOB_ID = None
        invalidate_env_cache()


def load_history_records() -> list[dict[str, Any]]:
    with HISTORY_LOCK:
        if not HISTORY_FILE.is_file():
            return []
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []


def save_history_records(records: list[dict[str, Any]]) -> None:
    ensure_directories()
    with HISTORY_LOCK:
        HISTORY_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def append_history_record(record: dict[str, Any]) -> None:
    records = load_history_records()
    records = [r for r in records if r.get("id") != record.get("id")]
    records.insert(0, record)
    save_history_records(records[:100])


def compute_cache_bytes() -> int:
    total = 0
    for folder in (UPLOADS_DIR, OUTPUTS_DIR):
        if folder.is_dir():
            for p in folder.rglob("*"):
                if p.is_file():
                    try:
                        total += p.stat().st_size
                    except OSError:
                        pass
    return total


def run_worker_subprocess(
    job: JobState,
    cmd: list[str],
    extra_env: dict[str, str] | None = None,
    on_success: Any = None,
) -> None:
    """Execute align_worker.py and forward its structured progress events."""
    global ACTIVE_WORKER_JOB_ID
    try:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        if extra_env:
            env.update(extra_env)

        proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=SUBPROCESS_FLAGS,
        )
        job.process = proc
        final_result: dict[str, Any] | None = None
        done_payload: dict[str, Any] | None = None
        saw_error = False

        for line in proc.stdout or []:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("__PROGRESS__:"):
                raw_json = line[len("__PROGRESS__:"):]
                try:
                    payload = json.loads(raw_json)
                    ev = payload.pop("event", "log")
                    if ev == "done":
                        final_result = payload.get("result", payload)
                        done_payload = payload
                        # Defer pushing 'done' until on_success persists history
                        continue
                    if ev == "error":
                        saw_error = True
                    job.push(ev, payload)
                except json.JSONDecodeError:
                    job.push("log", {"message": line})
            else:
                job.push("log", {"message": line})

        rc = proc.wait()
        if job.status == "cancelled":
            return
        if rc == 0 and not saw_error:
            if on_success is not None:
                try:
                    on_success(final_result)
                except Exception:
                    pass
            job.push("done", done_payload if done_payload is not None else {"result": final_result})
            job.finish("done", result=final_result)
        else:
            if not saw_error:
                job.push("error", {"message": f"任务异常退出（退出码 {rc}）"})
            job.finish("error")
    except Exception as exc:
        if job.status != "cancelled":
            job.push("error", {"message": str(exc)})
            job.finish("error")
    finally:
        job.process = None
        with WORKER_LOCK:
            if ACTIVE_WORKER_JOB_ID == job.job_id:
                ACTIVE_WORKER_JOB_ID = None


def format_models_payload() -> dict[str, Any]:
    ensure_directories()
    models_out = []
    for m in MODEL_TIERS:
        info = inspect_model_dir(m["id"])
        models_out.append({**m, **info})
    return {
        "models": models_out,
        "align_dir": str(ALIGN_MODEL_DIR),
        "languages": SUPPORTED_LANGUAGES,
    }


def sanitize_filename(name: str) -> str:
    name = os.path.basename(name or "media.mp3")
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip()
    return name or "media.mp3"


class AlignmentHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal/log output concise and safe under pythonw (where stderr may be None)
        if sys.stderr is not None:
            sys.stderr.write(f"[HTTP] {self.address_string()} - {format % args}\n")
            sys.stderr.flush()

    def send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def check_local_origin(self) -> bool:
        """Block cross-site CSRF / DNS-rebinding requests on mutating endpoints."""
        host_header = (self.headers.get("Host") or "").strip().lower()
        origin = (self.headers.get("Origin") or "").strip()
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()

        if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
            self.close_connection = True
            self.send_json({"error": "拒绝跨站请求 (CSRF protection)"}, status=403)
            return False

        if origin:
            parsed_origin = urllib.parse.urlparse(origin)
            origin_host = (parsed_origin.netloc or "").strip().lower()
            if not origin_host or origin_host != host_header:
                self.close_connection = True
                self.send_json({"error": "拒绝跨站来源请求 (Origin mismatch)"}, status=403)
                return False

        return True

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if path == "/api/env/status":
            qs = urllib.parse.parse_qs(parsed.query)
            refresh = qs.get("refresh", ["0"])[0] in {"1", "true", "yes"}
            self.send_json(get_env_status(force_refresh=refresh))
            return

        if path == "/api/models":
            self.send_json(format_models_payload())
            return

        if path == "/api/history":
            self.handle_history_list()
            return

        if path.startswith("/api/history/"):
            record_id = path[len("/api/history/") :].strip("/")
            self.handle_history_detail(record_id)
            return

        if path.startswith("/api/jobs/") and path.endswith("/stream"):
            job_id = path[len("/api/jobs/") : -len("/stream")].strip("/")
            self.handle_sse_stream(job_id)
            return

        if path.startswith("/api/media/"):
            media_id = path[len("/api/media/") :].strip("/")
            self.handle_media_stream(media_id)
            return

        # Serve static frontend files
        self.handle_static(path)

    def do_POST(self) -> None:
        if not self.check_local_origin():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/env/install":
            self.handle_env_install()
            return

        if path == "/api/models/download":
            self.handle_model_download()
            return

        if path == "/api/upload/media":
            self.handle_media_upload(parsed.query)
            return

        if path == "/api/align":
            self.handle_align()
            return

        if path == "/api/text/split":
            self.handle_text_split()
            return

        if path == "/api/cache/clear":
            self.handle_cache_clear()
            return

        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            job_id = path[len("/api/jobs/") : -len("/cancel")].strip("/")
            self.handle_job_cancel(job_id)
            return

        self.send_json({"error": "Not found"}, status=404)

    def do_PUT(self) -> None:
        if not self.check_local_origin():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/history/"):
            record_id = path[len("/api/history/") :].strip("/")
            self.handle_history_update(record_id)
            return

        self.send_json({"error": "Not found"}, status=404)

    def do_DELETE(self) -> None:
        if not self.check_local_origin():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/history/"):
            record_id = path[len("/api/history/") :].strip("/")
            self.handle_history_delete(record_id)
            return

        self.send_json({"error": "Not found"}, status=404)

    def handle_static(self, path: str) -> None:
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        web_root = WEB_DIR.resolve()
        file_path = (web_root / rel).resolve()
        if not file_path.is_relative_to(web_root) or not file_path.is_file():
            self.send_json({"error": "File not found"}, status=404)
            return
        mime, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif file_path.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif file_path.suffix == ".html":
            mime = "text/html; charset=utf-8"
        else:
            mime = mime or "application/octet-stream"

        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def handle_env_install(self) -> None:
        global ACTIVE_INSTALL_JOB_ID
        with INSTALL_LOCK:
            if ACTIVE_INSTALL_JOB_ID and ACTIVE_INSTALL_JOB_ID in JOBS:
                existing = JOBS[ACTIVE_INSTALL_JOB_ID]
                if existing.status == "running":
                    self.send_json({"job_id": existing.job_id, "already_running": True})
                    return

            try:
                body = self.read_json_body()
            except Exception:
                body = {}

            device_mode = str(body.get("device_mode", "auto")).strip() or "auto"
            pip_mirror = str(body.get("pip_mirror", "")).strip()
            align_lang = str(body.get("align_lang", "zh")).strip() or "zh"

            if device_mode != "auto" and device_mode not in TORCH_INDEX_MAP:
                self.send_json({"error": f"不支持的 PyTorch 后端: {device_mode}"}, status=400)
                return
            if pip_mirror not in ALLOWED_PIP_MIRRORS:
                self.send_json({"error": "不支持的 PyPI 镜像源地址，请从内置可信镜像列表中选择。"}, status=400)
                return
            if align_lang != "none" and not LANG_CODE_RE.fullmatch(align_lang):
                self.send_json({"error": f"无效的对齐语言代码: {align_lang}"}, status=400)
                return

            prune_finished_jobs()
            job_id = f"install_{uuid.uuid4().hex[:10]}"
            job = JobState(job_id, "install")
            JOBS[job_id] = job
            ACTIVE_INSTALL_JOB_ID = job_id

            t = threading.Thread(
                target=run_install_worker,
                args=(job, device_mode, pip_mirror, align_lang),
                daemon=True,
            )
            t.start()
            self.send_json({"job_id": job_id})

    def handle_model_download(self) -> None:
        global ACTIVE_WORKER_JOB_ID
        try:
            body = self.read_json_body()
        except Exception:
            self.send_json({"error": "Invalid JSON"}, status=400)
            return

        model_id = str(body.get("model", "base"))
        download_source = str(body.get("download_source", "modelscope")).strip() or "modelscope"
        hf_mirror = str(body.get("hf_mirror", "")).strip()
        proxy = str(body.get("proxy", "")).strip()
        if model_id not in MODEL_TIER_IDS:
            self.send_json({"error": f"不支持的模型等级: {model_id}"}, status=400)
            return
        if download_source not in {"modelscope", "hf_mirror", "huggingface"}:
            self.send_json({"error": f"不支持的下载源: {download_source}"}, status=400)
            return

        worker_py = resolve_worker_python()
        if not worker_py:
            self.send_json({"error": "尚未安装 WhisperX 运行环境，请先点击「一键安装运行环境」。"}, status=400)
            return

        with WORKER_LOCK:
            if ACTIVE_WORKER_JOB_ID and ACTIVE_WORKER_JOB_ID in JOBS and JOBS[ACTIVE_WORKER_JOB_ID].status == "running":
                self.send_json({"error": "已有下载或对齐任务正在运行，请等待完成或先取消当前任务。"}, status=409)
                return
            prune_finished_jobs()
            job_id = f"dl_{uuid.uuid4().hex[:10]}"
            job = JobState(job_id, "download")
            JOBS[job_id] = job
            ACTIVE_WORKER_JOB_ID = job_id

        cmd = [
            str(worker_py),
            str(BASE_DIR / "align_worker.py"),
            "--download-only",
            "--model",
            model_id,
            "--download-source",
            download_source,
        ]
        extra_env: dict[str, str] = {}
        if download_source == "hf_mirror":
            mirror_url = hf_mirror or "https://hf-mirror.com"
            cmd.extend(["--hf-mirror", mirror_url])
            extra_env["HF_ENDPOINT"] = mirror_url
        if proxy:
            cmd.extend(["--proxy", proxy])
            extra_env["HTTP_PROXY"] = proxy
            extra_env["HTTPS_PROXY"] = proxy

        t = threading.Thread(target=run_worker_subprocess, args=(job, cmd, extra_env), daemon=True)
        t.start()
        self.send_json({"job_id": job_id})

    def handle_media_upload(self, query: str) -> None:
        ensure_directories()
        qs = urllib.parse.parse_qs(query)
        raw_name = qs.get("filename", [""])[0] or self.headers.get("X-Filename", "")
        raw_name = urllib.parse.unquote(raw_name)
        safe_name = sanitize_filename(raw_name)
        ext = Path(safe_name).suffix.lower()

        if ext not in ALLOWED_MEDIA_EXTS:
            self.send_json(
                {"error": f"不支持的音视频格式 ({ext or '未知'})，请上传 MP3、MP4、WAV、M4A 等常见格式。"},
                status=400,
            )
            return

        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            self.send_json({"error": "上传文件为空"}, status=400)
            return

        media_id = uuid.uuid4().hex[:12]
        save_path = UPLOADS_DIR / f"{media_id}{ext}"

        remaining = length
        chunk_size = 256 * 1024
        with open(save_path, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(chunk_size, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)

        media_type = "video" if ext in VIDEO_EXTS else "audio"
        meta = {
            "media_id": media_id,
            "filename": safe_name,
            "path": str(save_path),
            "ext": ext,
            "size": save_path.stat().st_size,
            "media_type": media_type,
            "url": f"/api/media/{media_id}",
        }
        MEDIA_REGISTRY[media_id] = meta
        self.send_json(meta)

    def handle_media_stream(self, media_id: str) -> None:
        if not MEDIA_ID_RE.fullmatch(media_id):
            self.send_json({"error": "无效的媒体 ID"}, status=400)
            return
        meta = MEDIA_REGISTRY.get(media_id)
        if not meta:
            # Also try locating on disk after server restart
            matches = list(UPLOADS_DIR.glob(f"{media_id}.*"))
            if matches:
                p = matches[0]
                meta = {"path": str(p), "ext": p.suffix.lower()}
            else:
                self.send_json({"error": "媒体文件不存在"}, status=404)
                return

        file_path = Path(meta["path"]).resolve()
        if not file_path.is_relative_to(UPLOADS_DIR.resolve()) or not file_path.is_file():
            self.send_json({"error": "媒体文件不存在"}, status=404)
            return

        file_size = file_path.stat().st_size
        mime, _ = mimetypes.guess_type(str(file_path))
        mime = mime or "application/octet-stream"

        range_header = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header:
            m = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
            if m:
                g1, g2 = m.group(1), m.group(2)
                if g1:
                    start = int(g1)
                if g2:
                    end = min(int(g2), file_size - 1)
                elif not g1 and g2:
                    start = max(0, file_size - int(g2))
                if start > end or start >= file_size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT

        content_length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(content_length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()

        try:
            with open(file_path, "rb") as f:
                f.seek(start)
                left = content_length
                while left > 0:
                    data = f.read(min(256 * 1024, left))
                    if not data:
                        break
                    self.wfile.write(data)
                    left -= len(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def handle_text_split(self) -> None:
        try:
            body = self.read_json_body()
        except Exception:
            self.send_json({"error": "Invalid JSON"}, status=400)
            return

        text = str(body.get("text", ""))
        try:
            max_chars = int(body.get("max_chars", DEFAULT_MAX_CHARS))
        except (TypeError, ValueError):
            max_chars = DEFAULT_MAX_CHARS
        max_chars = max(0, min(120, max_chars))
        strip_trailing_punct = bool(body.get("strip_trailing_punct", False))

        lines = split_reference_sentences(
            text,
            max_chars=max_chars,
            strip_trailing_punct=strip_trailing_punct,
        )
        self.send_json({
            "lines": lines,
            "text": "\n".join(lines),
            "count": len(lines),
            "max_chars": max_chars,
            "strip_trailing_punct": strip_trailing_punct,
        })

    def handle_align(self) -> None:
        global ACTIVE_WORKER_JOB_ID
        try:
            body = self.read_json_body()
        except Exception:
            self.send_json({"error": "Invalid JSON"}, status=400)
            return

        media_id = str(body.get("media_id", "")).strip()
        text = str(body.get("text", ""))
        model_id = str(body.get("model", "base")).strip()
        language = str(body.get("language", "auto")).strip() or "auto"
        device = str(body.get("device", "auto")).strip()
        mode = str(body.get("mode", "asr_align")).strip()
        try:
            max_chars = int(body.get("max_chars", DEFAULT_MAX_CHARS))
        except (TypeError, ValueError):
            max_chars = DEFAULT_MAX_CHARS
        max_chars = max(0, min(120, max_chars))
        strip_trailing_punct = bool(body.get("strip_trailing_punct", False))
        download_source = str(body.get("download_source", "modelscope")).strip() or "modelscope"
        hf_mirror = str(body.get("hf_mirror", "")).strip()
        proxy = str(body.get("proxy", "")).strip()

        if model_id not in MODEL_TIER_IDS:
            self.send_json({"error": f"不支持的模型等级: {model_id}"}, status=400)
            return
        if download_source not in {"modelscope", "hf_mirror", "huggingface"}:
            self.send_json({"error": f"不支持的下载源: {download_source}"}, status=400)
            return
        if not MEDIA_ID_RE.fullmatch(media_id):
            self.send_json({"error": "请先上传或拖拽 MP3/MP4 音视频文件。"}, status=400)
            return

        meta = MEDIA_REGISTRY.get(media_id)
        if not meta or not Path(meta["path"]).is_file():
            self.send_json({"error": "请先上传或拖拽 MP3/MP4 音视频文件。"}, status=400)
            return

        if not shutil.which("ffmpeg"):
            self.send_json(
                {
                    "error": "未检测到 FFmpeg，无法解码音视频。请先安装 FFmpeg（Windows 可在终端运行 winget install Gyan.FFmpeg）并重启工作台。"
                },
                status=400,
            )
            return

        worker_py = resolve_worker_python()
        if not worker_py:
            self.send_json({"error": "尚未安装 WhisperX 运行环境，请先点击「一键安装运行环境」。"}, status=400)
            return

        ensure_directories()
        with WORKER_LOCK:
            if ACTIVE_WORKER_JOB_ID and ACTIVE_WORKER_JOB_ID in JOBS and JOBS[ACTIVE_WORKER_JOB_ID].status == "running":
                self.send_json({"error": "已有下载或对齐任务正在运行，请等待完成或先取消当前任务。"}, status=409)
                return
            prune_finished_jobs()
            job_id = f"align_{uuid.uuid4().hex[:10]}"
            job = JobState(job_id, "align")
            JOBS[job_id] = job
            ACTIVE_WORKER_JOB_ID = job_id

        text_file = OUTPUTS_DIR / f"{job_id}_text.txt"
        output_file = OUTPUTS_DIR / f"{job_id}_result.json"
        if text.strip():
            text_file.write_text(text, encoding="utf-8")

        cmd = [
            str(worker_py),
            str(BASE_DIR / "align_worker.py"),
            "--audio",
            meta["path"],
            "--output",
            str(output_file),
            "--model",
            model_id,
            "--language",
            language,
            "--device",
            device,
            "--mode",
            mode,
            "--max-chars",
            str(max_chars),
            "--download-source",
            download_source,
        ]
        if strip_trailing_punct:
            cmd.append("--strip-trailing-punct")
        if text.strip():
            cmd.extend(["--text-file", str(text_file)])
        extra_env: dict[str, str] = {}
        if download_source == "hf_mirror":
            mirror_url = hf_mirror or "https://hf-mirror.com"
            cmd.extend(["--hf-mirror", mirror_url])
            extra_env["HF_ENDPOINT"] = mirror_url
        if proxy:
            cmd.extend(["--proxy", proxy])
            extra_env["HTTP_PROXY"] = proxy
            extra_env["HTTPS_PROXY"] = proxy

        def _record_history(result: dict[str, Any] | None) -> None:
            segs = (result or {}).get("segments", []) if isinstance(result, dict) else []
            append_history_record({
                "id": job_id,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "media_id": media_id,
                "filename": meta.get("filename", ""),
                "media_type": meta.get("media_type", "audio"),
                "media_size": meta.get("size", 0),
                "media_url": meta.get("url", f"/api/media/{media_id}"),
                "model": model_id,
                "language": (result or {}).get("language", language) if isinstance(result, dict) else language,
                "mode": mode,
                "max_chars": max_chars,
                "strip_trailing_punct": strip_trailing_punct,
                "duration": (result or {}).get("duration", 0) if isinstance(result, dict) else 0,
                "segment_count": len(segs),
                "text_preview": text.strip()[:80],
                "text_file": str(text_file) if text.strip() else "",
                "result_file": str(output_file),
            })

        t = threading.Thread(
            target=run_worker_subprocess,
            args=(job, cmd, extra_env, _record_history),
            daemon=True,
        )
        t.start()
        self.send_json({"job_id": job_id})

    def handle_history_list(self) -> None:
        records = load_history_records()
        out = []
        for r in records:
            media_id = r.get("media_id", "")
            media_exists = bool(list(UPLOADS_DIR.glob(f"{media_id}.*"))) if media_id else False
            out.append({**r, "media_exists": media_exists})
        self.send_json({"records": out, "cache_bytes": compute_cache_bytes()})

    def handle_history_detail(self, record_id: str) -> None:
        if not RECORD_ID_RE.fullmatch(record_id):
            self.send_json({"error": "无效的记录 ID"}, status=400)
            return
        records = load_history_records()
        rec = next((r for r in records if r.get("id") == record_id), None)
        if not rec:
            self.send_json({"error": "记录不存在"}, status=404)
            return

        result_data: dict[str, Any] = {"segments": []}
        result_file = Path(rec.get("result_file", ""))
        if result_file.is_file():
            try:
                result_data = json.loads(result_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        ref_text = ""
        text_file = Path(rec.get("text_file", "")) if rec.get("text_file") else None
        if text_file and text_file.is_file():
            ref_text = text_file.read_text(encoding="utf-8", errors="replace")

        media_id = rec.get("media_id", "")
        media_matches = (
            list(UPLOADS_DIR.glob(f"{media_id}.*"))
            if media_id and MEDIA_ID_RE.fullmatch(media_id)
            else []
        )
        media_exists = bool(media_matches)
        if media_exists and media_id not in MEDIA_REGISTRY:
            p = media_matches[0]
            MEDIA_REGISTRY[media_id] = {
                "media_id": media_id,
                "filename": rec.get("filename", p.name),
                "path": str(p),
                "ext": p.suffix.lower(),
                "size": p.stat().st_size,
                "media_type": rec.get("media_type", "video" if p.suffix.lower() in VIDEO_EXTS else "audio"),
                "url": f"/api/media/{media_id}",
            }

        self.send_json({
            "record": rec,
            "media_exists": media_exists,
            "reference_text": ref_text,
            "result": result_data,
        })

    def handle_history_update(self, record_id: str) -> None:
        if not RECORD_ID_RE.fullmatch(record_id):
            self.send_json({"error": "无效的记录 ID"}, status=400)
            return
        try:
            body = self.read_json_body()
        except Exception:
            self.send_json({"error": "Invalid JSON"}, status=400)
            return

        segments = body.get("segments")
        if not isinstance(segments, list):
            self.send_json({"error": "无效的字幕列表"}, status=400)
            return

        records = load_history_records()
        rec = next((r for r in records if r.get("id") == record_id), None)
        if not rec:
            self.send_json({"error": "记录不存在"}, status=404)
            return

        result_file_str = rec.get("result_file", "")
        result_file = Path(result_file_str).resolve() if result_file_str else (OUTPUTS_DIR / f"{record_id}_result.json").resolve()
        if not result_file.is_relative_to(OUTPUTS_DIR.resolve()):
            self.send_json({"error": "非法结果文件路径"}, status=400)
            return

        payload: dict[str, Any] = {}
        if result_file.is_file():
            try:
                loaded = json.loads(result_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
            except Exception:
                payload = {}
        payload["segments"] = segments
        result_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        rec["segment_count"] = len(segments)
        save_history_records(records)
        self.send_json({"ok": True, "segment_count": len(segments)})

    def handle_history_delete(self, record_id: str) -> None:
        if not RECORD_ID_RE.fullmatch(record_id):
            self.send_json({"error": "无效的记录 ID"}, status=400)
            return
        records = load_history_records()
        target = next((r for r in records if r.get("id") == record_id), None)
        if not target:
            self.send_json({"error": "记录不存在"}, status=404)
            return

        remaining = [r for r in records if r.get("id") != record_id]
        save_history_records(remaining)

        for key in ("result_file", "text_file"):
            p_str = target.get(key)
            if p_str:
                try:
                    p = Path(p_str).resolve()
                    if p.is_relative_to(OUTPUTS_DIR.resolve()):
                        p.unlink(missing_ok=True)
                except OSError:
                    pass

        # Remove uploaded media file if no other record references it
        media_id = target.get("media_id", "")
        still_used = any(r.get("media_id") == media_id for r in remaining)
        if media_id and MEDIA_ID_RE.fullmatch(media_id) and not still_used:
            for m in UPLOADS_DIR.glob(f"{media_id}.*"):
                try:
                    m.unlink(missing_ok=True)
                except OSError:
                    pass
            MEDIA_REGISTRY.pop(media_id, None)

        self.send_json({"ok": True, "cache_bytes": compute_cache_bytes()})

    def handle_cache_clear(self) -> None:
        save_history_records([])
        for folder in (UPLOADS_DIR, OUTPUTS_DIR):
            if folder.is_dir():
                for p in folder.iterdir():
                    if p.name == ".gitkeep":
                        continue
                    try:
                        if p.is_file():
                            p.unlink(missing_ok=True)
                        elif p.is_dir():
                            shutil.rmtree(p, ignore_errors=True)
                    except OSError:
                        pass
        MEDIA_REGISTRY.clear()
        self.send_json({"ok": True, "cache_bytes": compute_cache_bytes()})

    def handle_job_cancel(self, job_id: str) -> None:
        global ACTIVE_WORKER_JOB_ID
        job = JOBS.get(job_id)
        if not job:
            self.send_json({"error": "任务不存在"}, status=404)
            return
        job.status = "cancelled"
        terminate_process_tree(job.process)
        with WORKER_LOCK:
            if ACTIVE_WORKER_JOB_ID == job_id:
                ACTIVE_WORKER_JOB_ID = None
        job.push("cancelled", {"message": "任务已取消"})
        job.finish("cancelled")
        self.send_json({"ok": True})

    def handle_sse_stream(self, job_id: str) -> None:
        job = JOBS.get(job_id)
        if not job:
            self.send_json({"error": "任务不存在"}, status=404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        cursor = 0
        try:
            while True:
                with job.cond:
                    while cursor >= len(job.events) and job.status == "running":
                        job.cond.wait(timeout=10.0)
                        if cursor >= len(job.events) and job.status == "running":
                            # Send SSE keepalive comment
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()

                    batch = job.events[cursor:]
                    cursor = len(job.events)
                    done = job.status != "running"

                for item in batch:
                    ev = item["event"]
                    payload = json.dumps(item["data"], ensure_ascii=False)
                    msg = f"event: {ev}\ndata: {payload}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                self.wfile.flush()

                if done:
                    break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Suppress benign client-disconnect tracebacks (e.g. WinError 10053 during media seeking)."""

    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc_type, _, _ = sys.exc_info()
        if exc_type and issubclass(exc_type, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def main() -> None:
    import argparse

    # When launched windowless via pythonw.exe, redirect stdout/stderr to server.log
    if sys.stdout is None or sys.stderr is None:
        log_fp = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_fp
        if sys.stderr is None:
            sys.stderr = log_fp

    parser = argparse.ArgumentParser(description="WhisperX 音文对齐工作台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    try:
        server = QuietThreadingHTTPServer((args.host, args.port), AlignmentHandler)
    except OSError:
        # Already running on this port — just open the browser and exit cleanly
        if not args.no_browser:
            webbrowser.open(f"http://{args.host}:{args.port}")
        return

    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    url = f"http://{args.host}:{args.port}"
    host_py_compat = evaluate_python_version(tuple(sys.version_info[:3]))
    print("=" * 60)
    print(f"  WhisperX 音文对齐工作台已启动: {url} (PID: {os.getpid()})")
    print(f"  Python 版本: {host_py_compat['version']} ({'兼容' if host_py_compat['compatible'] else '不兼容，推荐 ' + SUPPORTED_PYTHON_LABEL})")
    if not host_py_compat["compatible"]:
        print(f"  [警告] {host_py_compat['warning']}")
    print(f"  模型独立目录根路径: {BASE_DIR / 'models'}")
    print("  运行 stop.bat 可静默停止服务" if os.name == "nt" else "  按 Ctrl+C 停止服务")
    print("=" * 60, flush=True)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
    finally:
        server.server_close()
        PID_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
