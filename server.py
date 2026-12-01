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
    BASE_DIR,
    MODEL_TIER_IDS,
    MODEL_TIERS,
    OUTPUTS_DIR,
    SUPPORTED_LANGUAGES,
    UPLOADS_DIR,
    VENV_DIR,
    WEB_DIR,
    ensure_directories,
    inspect_align_models,
    inspect_model_dir,
)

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
INSTALL_LOCK = threading.Lock()
ACTIVE_INSTALL_JOB_ID: str | None = None
PID_FILE = BASE_DIR / ".server.pid"
LOG_FILE = BASE_DIR / "server.log"
HISTORY_FILE = OUTPUTS_DIR / "history.json"
HISTORY_LOCK = threading.Lock()
SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
MIN_PYTHON_VERSION = (3, 10)
MAX_PYTHON_VERSION = (3, 12)
SUPPORTED_PYTHON_LABEL = "Python 3.10 – 3.12"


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
            timeout=15,
            check=False,
            creationflags=SUBPROCESS_FLAGS,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            return json.loads(lines[-1])
    except Exception as exc:
        return {"ready": False, "error": str(exc)}
    return {"ready": False}


def get_env_status() -> dict[str, Any]:
    global ACTIVE_INSTALL_JOB_ID
    venv_py = get_venv_python()
    ffmpeg_path = shutil.which("ffmpeg")
    has_gpu, gpu_name = detect_nvidia_gpu()

    info = probe_python_whisperx(venv_py)
    source = "venv" if info.get("ready") else None

    # Fallback: check current Python interpreter if .venv isn't ready yet
    if not info.get("ready"):
        sys_info = probe_python_whisperx(Path(sys.executable))
        if sys_info.get("ready"):
            info = sys_info
            source = "system"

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

    return {
        "ready": bool(info.get("ready")),
        "source": source,
        "python_path": info.get("python") or str(venv_py if venv_py.exists() else sys.executable),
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
    venv_py = get_venv_python()
    if probe_python_whisperx(venv_py).get("ready"):
        return venv_py
    sys_py = Path(sys.executable)
    if probe_python_whisperx(sys_py).get("ready"):
        return sys_py
    return None


def run_install_worker(job: JobState, device_mode: str, pip_mirror: str, align_lang: str = "zh") -> None:
    """Create .venv, install PyTorch + WhisperX, and download the alignment model with live log streaming."""
    global ACTIVE_INSTALL_JOB_ID
    try:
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
                device_mode = "cuda121"
                job.push("log", {"message": f"检测到 NVIDIA GPU ({gpu_name})，将安装 CUDA 12.1 版本 PyTorch。"})
            else:
                device_mode = "cpu"
                job.push("log", {"message": "未检测到 NVIDIA GPU，将安装 CPU 优化版本 PyTorch。"})

        # Step 1: Create virtual environment
        if not venv_py.exists():
            job.push("progress", {"percent": 10, "stage": "venv", "message": f"正在创建独立虚拟环境: {VENV_DIR}"})
            proc = subprocess.Popen(
                [sys.executable, "-m", "venv", str(VENV_DIR)],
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
        run_pip(25, "pip", "正在升级 pip 与基础构建工具...", pip_base + ["pip", "setuptools", "wheel"] + mirror_args)

        # Step 3: Install PyTorch + torchaudio
        torch_index_map = {
            "cpu": "https://download.pytorch.org/whl/cpu",
            "cuda118": "https://download.pytorch.org/whl/cu118",
            "cuda121": "https://download.pytorch.org/whl/cu121",
            "cuda124": "https://download.pytorch.org/whl/cu124",
        }
        torch_index = torch_index_map.get(device_mode, torch_index_map["cpu"])
        run_pip(
            45,
            "torch",
            f"正在安装 PyTorch & torchaudio ({device_mode})...",
            [str(venv_py), "-m", "pip", "install", "torch", "torchaudio", "--index-url", torch_index],
        )

        # Step 4: Install WhisperX
        run_pip(
            75,
            "whisperx",
            "正在安装 WhisperX 及其依赖（faster-whisper / ctranslate2 / transformers 等）...",
            [str(venv_py), "-m", "pip", "install", "whisperx"] + mirror_args,
        )

        # Step 5: Verify WhisperX
        job.push("progress", {"percent": 75, "stage": "verify", "message": "正在校验 WhisperX 运行环境..."})
        check = probe_python_whisperx(venv_py)
        if not check.get("ready"):
            raise RuntimeError(f"安装完成但导入 WhisperX 失败: {check.get('whisperx_error', '未知错误')}")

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

        job.push(
            "progress",
            {
                "percent": 100,
                "stage": "done",
                "message": f"WhisperX 环境与对齐模型安装完成！PyTorch {check.get('torch')} | CUDA: {check.get('cuda')}",
            },
        )
        job.push("done", {"env": get_env_status()})
        job.finish("done", result={"env": get_env_status()})
    except Exception as exc:
        if job.status != "cancelled":
            job.push("error", {"message": str(exc)})
            job.finish("error")
    finally:
        job.process = None
        ACTIVE_INSTALL_JOB_ID = None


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

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/env/status":
            self.send_json(get_env_status())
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

        if path == "/api/cache/clear":
            self.handle_cache_clear()
            return

        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            job_id = path[len("/api/jobs/") : -len("/cancel")].strip("/")
            self.handle_job_cancel(job_id)
            return

        self.send_json({"error": "Not found"}, status=404)

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/history/"):
            record_id = path[len("/api/history/") :].strip("/")
            self.handle_history_delete(record_id)
            return

        self.send_json({"error": "Not found"}, status=404)

    def handle_static(self, path: str) -> None:
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        file_path = (WEB_DIR / rel).resolve()
        if not str(file_path).startswith(str(WEB_DIR.resolve())) or not file_path.is_file():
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

            device_mode = str(body.get("device_mode", "auto"))
            pip_mirror = str(body.get("pip_mirror", "")).strip()
            align_lang = str(body.get("align_lang", "zh")).strip() or "zh"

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

        worker_py = resolve_worker_python()
        if not worker_py:
            self.send_json({"error": "尚未安装 WhisperX 运行环境，请先点击「一键安装运行环境」。"}, status=400)
            return

        job_id = f"dl_{uuid.uuid4().hex[:10]}"
        job = JobState(job_id, "download")
        JOBS[job_id] = job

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

        file_path = Path(meta["path"])
        if not file_path.is_file():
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

    def handle_align(self) -> None:
        try:
            body = self.read_json_body()
        except Exception:
            self.send_json({"error": "Invalid JSON"}, status=400)
            return

        media_id = str(body.get("media_id", "")).strip()
        text = str(body.get("text", ""))
        model_id = str(body.get("model", "base")).strip()
        language = str(body.get("language", "auto")).strip()
        device = str(body.get("device", "auto")).strip()
        mode = str(body.get("mode", "asr_align")).strip()
        download_source = str(body.get("download_source", "modelscope")).strip() or "modelscope"
        hf_mirror = str(body.get("hf_mirror", "")).strip()
        proxy = str(body.get("proxy", "")).strip()

        if model_id not in MODEL_TIER_IDS:
            self.send_json({"error": f"不支持的模型等级: {model_id}"}, status=400)
            return

        meta = MEDIA_REGISTRY.get(media_id)
        if not meta or not Path(meta["path"]).is_file():
            self.send_json({"error": "请先上传或拖拽 MP3/MP4 音视频文件。"}, status=400)
            return

        worker_py = resolve_worker_python()
        if not worker_py:
            self.send_json({"error": "尚未安装 WhisperX 运行环境，请先点击「一键安装运行环境」。"}, status=400)
            return

        ensure_directories()
        job_id = f"align_{uuid.uuid4().hex[:10]}"
        job = JobState(job_id, "align")
        JOBS[job_id] = job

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
            "--download-source",
            download_source,
        ]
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
        media_matches = list(UPLOADS_DIR.glob(f"{media_id}.*")) if media_id else []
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

    def handle_history_delete(self, record_id: str) -> None:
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
                    Path(p_str).unlink(missing_ok=True)
                except OSError:
                    pass

        # Remove uploaded media file if no other record references it
        media_id = target.get("media_id", "")
        still_used = any(r.get("media_id") == media_id for r in remaining)
        if media_id and not still_used:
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
        job = JOBS.get(job_id)
        if not job:
            self.send_json({"error": "任务不存在"}, status=404)
            return
        job.status = "cancelled"
        if job.process and job.process.poll() is None:
            try:
                job.process.terminate()
            except Exception:
                pass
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
        server = ThreadingHTTPServer((args.host, args.port), AlignmentHandler)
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
    print("  运行 stop.bat 可静默停止服务")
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
