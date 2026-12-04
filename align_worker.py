"""WhisperX forced audio-text alignment worker.

Runs inside the dedicated WhisperX virtual environment (.venv).
Communicates structured progress events to stdout using `__PROGRESS__:{json}`.
"""

from __future__ import annotations

import argparse
import difflib
import gc
import json
import os
import re
import sys
import time
import traceback
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from model_config import (
    ALIGN_MODEL_DIR,
    MODELSCOPE_ALIGN_REPOS,
    MODELSCOPE_WHISPER_REPOS,
    NLTK_DATA_DIR,
    ensure_directories,
    find_local_whisper_model_dir,
    get_model_dir,
)
from text_splitter import (
    DEFAULT_MAX_CHARS,
    clean_input_text,
    join_fragments,
    slice_aligned_chunk_to_sentences,
    split_reference_sentences,
    visual_length,
)


def emit(event: str, **payload: Any) -> None:
    """Emit a structured JSON progress event on stdout."""
    data = {"event": event, **payload}
    print(f"__PROGRESS__:{json.dumps(data, ensure_ascii=False)}", flush=True)


def normalize_for_match(text: str) -> str:
    """Lowercase and strip punctuation/spaces for fuzzy sequence alignment."""
    return re.sub(r"[\s\W_]+", "", text.lower(), flags=re.UNICODE)


def detect_language_from_text(text: str) -> str:
    """Simple heuristic language fallback when audio language is auto and direct mode is used."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    kana = len(re.findall(r"[\u3040-\u30ff]", text))
    hangul = len(re.findall(r"[\uac00-\ud7af]", text))
    latin = len(re.findall(r"[a-zA-Z]", text))
    if kana > 3:
        return "ja"
    if hangul > 3:
        return "ko"
    if cjk >= max(3, latin // 4):
        return "zh"
    return "en"


def map_user_sentences_to_asr(
    user_sentences: list[str],
    asr_segments: list[dict[str, Any]],
    audio_duration: float,
) -> list[dict[str, Any]]:
    """Map user-provided sentences onto rough [start, end] windows using ASR anchor segments.

    This preserves 100% of the user's exact text while giving WhisperX's wav2vec2 aligner
    accurate time windows to perform phoneme-level forced alignment.
    """
    if not asr_segments:
        return proportional_segments(user_sentences, audio_duration)

    # Build character-level timeline from ASR segments
    asr_chars: list[str] = []
    asr_times: list[float] = []
    for seg in asr_segments:
        s_start = float(seg.get("start", 0.0))
        s_end = float(seg.get("end", s_start + 0.5))
        norm = normalize_for_match(seg.get("text", ""))
        if not norm:
            continue
        n = len(norm)
        for idx, ch in enumerate(norm):
            asr_chars.append(ch)
            t = s_start + (s_end - s_start) * ((idx + 0.5) / n)
            asr_times.append(t)

    asr_str = "".join(asr_chars)
    if not asr_str:
        return proportional_segments(user_sentences, audio_duration)

    # Build concatenated normalized user text with sentence boundary indices
    user_chars: list[str] = []
    sent_spans: list[tuple[int, int]] = []
    for sent in user_sentences:
        start_idx = len(user_chars)
        norm = normalize_for_match(sent)
        user_chars.extend(list(norm))
        end_idx = len(user_chars)
        sent_spans.append((start_idx, end_idx))

    user_str = "".join(user_chars)
    if not user_str:
        return proportional_segments(user_sentences, audio_duration)

    # Sequence matching between normalized user text and ASR text
    matcher = difflib.SequenceMatcher(None, user_str, asr_str, autojunk=False)
    blocks = matcher.get_matching_blocks()

    # Build anchor mapping from every matched user char index -> exact ASR audio time
    # (recording interior block characters preserves real pauses/silences between sentences)
    anchors: list[tuple[int, float]] = [(0, max(0.0, float(asr_segments[0].get("start", 0.0))))]
    max_asr_idx = len(asr_times) - 1
    for block in blocks:
        if block.size == 0:
            continue
        for offset in range(block.size):
            u_idx = block.a + offset
            a_idx = min(block.b + offset, max_asr_idx)
            anchors.append((u_idx, asr_times[a_idx]))
    anchors.append((len(user_str), min(audio_duration, float(asr_segments[-1].get("end", audio_duration)))))

    # Sort and enforce monotonic time
    anchors.sort(key=lambda x: x[0])
    dedup_anchors: list[tuple[int, float]] = []
    for u_idx, t_val in anchors:
        if dedup_anchors and dedup_anchors[-1][0] == u_idx:
            dedup_anchors[-1] = (u_idx, max(dedup_anchors[-1][1], t_val))
        else:
            if dedup_anchors and t_val < dedup_anchors[-1][1]:
                t_val = dedup_anchors[-1][1]
            dedup_anchors.append((u_idx, t_val))

    def interp_time(u_pos: int) -> float:
        if u_pos <= dedup_anchors[0][0]:
            return dedup_anchors[0][1]
        if u_pos >= dedup_anchors[-1][0]:
            return dedup_anchors[-1][1]
        # Binary search
        lo, hi = 0, len(dedup_anchors) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if dedup_anchors[mid][0] <= u_pos:
                lo = mid
            else:
                hi = mid
        u0, t0 = dedup_anchors[lo]
        u1, t1 = dedup_anchors[hi]
        if u1 == u0:
            return t0
        ratio = (u_pos - u0) / (u1 - u0)
        return t0 + ratio * (t1 - t0)

    mapped: list[dict[str, Any]] = []
    for sent, (u_start, u_end) in zip(user_sentences, sent_spans):
        t_start = interp_time(u_start)
        # Use u_end - 1 (last char of current sentence) instead of exclusive u_end
        # so long silences/interludes before the next sentence don't stretch this segment.
        t_end = interp_time(max(u_end - 1, u_start))
        if t_end < t_start:
            t_end = t_start
        # Pad slightly so wav2vec2 aligner captures boundary phonemes cleanly
        pad_start = max(0.0, t_start - 0.35)
        pad_end = min(audio_duration, max(t_end + 0.35, pad_start + 0.5))
        mapped.append({
            "text": sent,
            "start": round(pad_start, 3),
            "end": round(pad_end, 3),
            "raw_start": round(t_start, 3),
            "raw_end": round(max(t_end, t_start + 0.15), 3),
        })

    return mapped


def proportional_segments(user_sentences: list[str], audio_duration: float) -> list[dict[str, Any]]:
    """Fallback proportional time distribution across the audio duration."""
    weights = [max(1, len(normalize_for_match(s))) for s in user_sentences]
    total_w = sum(weights) or 1
    cursor = 0.0
    result = []
    for sent, w in zip(user_sentences, weights):
        dur = audio_duration * (w / total_w)
        raw_start = cursor
        raw_end = min(audio_duration, cursor + dur)
        start = max(0.0, raw_start - 0.25)
        end = min(audio_duration, raw_end + 0.25)
        result.append({
            "text": sent,
            "start": round(start, 3),
            "end": round(max(end, start + 0.4), 3),
            "raw_start": round(raw_start, 3),
            "raw_end": round(max(raw_end, raw_start + 0.15), 3),
        })
        cursor += dur
    return result


def build_alignment_chunks(
    mapped_sentences: list[dict[str, Any]],
    audio_duration: float,
    max_chunk_visual: float = 68.0,
    max_gap: float = 1.8,
    max_chunk_dur: float = 18.0,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Group contiguous short pre-segmented sentences into continuous alignment chunks.

    Running wav2vec2 CTC alignment over ~10-18s continuous speech windows prevents
    boundary phoneme clipping on short subtitle lines, then slices back cleanly
    to the exact pre-segmented user lines using word-level timestamps.
    """
    if not mapped_sentences:
        return [], []

    groups: list[list[dict[str, Any]]] = []
    cur_group: list[dict[str, Any]] = []
    cur_text = ""

    for item in mapped_sentences:
        if not cur_group:
            cur_group = [item]
            cur_text = item["text"]
            continue

        prev = cur_group[-1]
        first = cur_group[0]
        gap = float(item.get("raw_start", item["start"])) - float(prev.get("raw_end", prev["end"]))
        combined_dur = float(item.get("raw_end", item["end"])) - float(first.get("raw_start", first["start"]))
        candidate_text = join_fragments(cur_text, item["text"])

        if gap <= max_gap and combined_dur <= max_chunk_dur and visual_length(candidate_text) <= max_chunk_visual:
            cur_group.append(item)
            cur_text = candidate_text
        else:
            groups.append(cur_group)
            cur_group = [item]
            cur_text = item["text"]

    if cur_group:
        groups.append(cur_group)

    chunk_segments: list[dict[str, Any]] = []
    for grp in groups:
        merged_text = ""
        for item in grp:
            merged_text = join_fragments(merged_text, item["text"])
        raw_s = float(grp[0].get("raw_start", grp[0]["start"]))
        raw_e = float(grp[-1].get("raw_end", grp[-1]["end"]))
        pad_s = max(0.0, raw_s - 0.5)
        pad_e = min(audio_duration, max(raw_e + 0.5, pad_s + 0.5))
        chunk_segments.append({
            "text": merged_text,
            "start": round(pad_s, 3),
            "end": round(pad_e, 3),
        })

    return chunk_segments, groups


def resolve_device_and_compute(requested_device: str, requested_compute: str) -> tuple[str, str]:
    import torch

    if requested_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested_device
        if device == "cuda" and not torch.cuda.is_available():
            emit("log", message="未检测到可用 CUDA GPU，已自动回退到 CPU 模式。")
            device = "cpu"

    if requested_compute == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    else:
        compute_type = requested_compute
        if device == "cpu" and compute_type == "float16":
            compute_type = "int8"

    return device, compute_type


def normalize_output_segments(aligned_result: dict[str, Any]) -> list[dict[str, Any]]:
    """Clean and standardize WhisperX aligned segments and word timestamps."""
    segments: list[dict[str, Any]] = []
    raw_segments = aligned_result.get("segments", [])
    for seg in raw_segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = round(float(seg.get("start", 0.0)), 3)
        end = round(float(seg.get("end", start + 0.5)), 3)
        if end < start:
            end = round(start + 0.3, 3)

        words_out = []
        for w in seg.get("words", []) or []:
            w_text = str(w.get("word", "")).strip()
            if not w_text:
                continue
            w_entry: dict[str, Any] = {"word": w_text}
            if "start" in w and w["start"] is not None:
                w_entry["start"] = round(float(w["start"]), 3)
            if "end" in w and w["end"] is not None:
                w_entry["end"] = round(float(w["end"]), 3)
            if "score" in w and w["score"] is not None:
                w_entry["score"] = round(float(w["score"]), 3)
            words_out.append(w_entry)

        # Fill missing word timestamps via linear interpolation inside segment
        if words_out:
            n_words = len(words_out)
            for wi, w_entry in enumerate(words_out):
                if "start" not in w_entry or "end" not in w_entry:
                    frac0 = wi / n_words
                    frac1 = (wi + 1) / n_words
                    w_entry.setdefault("start", round(start + (end - start) * frac0, 3))
                    w_entry.setdefault("end", round(start + (end - start) * frac1, 3))

        # Prevent consecutive subtitle timestamps from overlapping
        if segments:
            prev = segments[-1]
            if prev["end"] > start:
                if start >= prev["start"] + 0.08:
                    prev["end"] = start
                else:
                    prev["end"] = round(prev["start"] + 0.08, 3)
                    start = prev["end"]
                    if end < start + 0.08:
                        end = round(start + 0.08, 3)
                for pw in prev["words"]:
                    if pw.get("end", 0.0) > prev["end"]:
                        pw["end"] = prev["end"]
                    if pw.get("start", 0.0) > prev["end"]:
                        pw["start"] = prev["end"]

        segments.append({
            "id": len(segments) + 1,
            "start": start,
            "end": end,
            "text": text,
            "words": words_out,
        })
    return segments


def resplit_asr_segments(
    segments: list[dict[str, Any]],
    max_chars: int,
    strip_trailing_punct: bool = False,
) -> list[dict[str, Any]]:
    """Split overly long pure-ASR aligned segments using their word timestamps."""
    if max_chars <= 0:
        return segments
    out: list[dict[str, Any]] = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        if visual_length(text) <= max_chars and not strip_trailing_punct:
            out.append(seg)
            continue
        sub_sents = split_reference_sentences(
            text,
            max_chars=max_chars,
            strip_trailing_punct=strip_trailing_punct,
        )
        if len(sub_sents) <= 1:
            if sub_sents:
                out.append({**seg, "text": sub_sents[0]})
            else:
                out.append(seg)
        else:
            out.extend(slice_aligned_chunk_to_sentences(seg, sub_sents))
    return out


def download_from_modelscope(
    repo_id: str,
    dest_dir: Path,
    pct_start: int = 10,
    pct_end: int = 40,
    label: str = "模型",
) -> Path:
    """Download a model repository directly from ModelScope (魔搭社区, China mirror).

    Uses Python stdlib urllib so no extra SDK is required, with real-time progress
    reporting and atomic .part file writes.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files?Revision=master&Recursive=True"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) WhisperX-Studio/1.0"}

    emit("log", message=f"正在从魔搭社区 (ModelScope) 获取文件列表: {repo_id}")
    req = urllib.request.Request(api_url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    files = (meta.get("Data") or {}).get("Files") or []
    ignored_suffixes = (".md", ".gitattributes", ".msgpack", ".h5", ".ot", ".onnx", ".tflite", ".pb")
    blobs = [
        f
        for f in files
        if f.get("Type") == "blob"
        and not str(f.get("Name", "")).startswith(".")
        and not str(f.get("Path", "")).lower().endswith(ignored_suffixes)
    ]
    # If both model.safetensors and pytorch_model.bin exist, only download safetensors
    blob_names = {str(f.get("Name", "")).lower() for f in blobs}
    if "model.safetensors" in blob_names and "pytorch_model.bin" in blob_names:
        blobs = [f for f in blobs if str(f.get("Name", "")).lower() != "pytorch_model.bin"]
    if not blobs:
        raise RuntimeError(f"魔搭社区仓库 {repo_id} 未返回可下载的模型文件。")

    total_bytes = sum(int(f.get("Size") or 0) for f in blobs)
    downloaded_total = 0

    dest_root = dest_dir.resolve()
    for item in blobs:
        rel_path = str(item["Path"]).lstrip("/")
        file_size = int(item.get("Size") or 0)
        target_path = (dest_root / rel_path).resolve()
        if not target_path.is_relative_to(dest_root):
            emit("log", message=f"跳过非法路径文件: {rel_path}")
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)

        # Skip already downloaded files with matching size
        if target_path.is_file() and file_size > 0 and target_path.stat().st_size == file_size:
            downloaded_total += file_size
            emit("log", message=f"已存在完整文件，跳过: {rel_path}")
            continue

        dl_url = (
            f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo"
            f"?Revision=master&FilePath={urllib.parse.quote(rel_path)}"
        )
        part_path = target_path.with_name(target_path.name + ".part")
        emit("log", message=f"开始下载 {rel_path} ({file_size / (1024 * 1024):.1f} MB)...")

        max_retries = 8
        for attempt in range(1, max_retries + 1):
            existing = part_path.stat().st_size if part_path.is_file() else 0
            if file_size > 0 and existing > file_size:
                part_path.unlink(missing_ok=True)
                existing = 0

            req_headers = dict(headers)
            if existing > 0:
                req_headers["Range"] = f"bytes={existing}-"

            file_req = urllib.request.Request(dl_url, headers=req_headers)
            t0 = time.monotonic()
            last_emit = t0
            session_bytes = 0

            try:
                with urllib.request.urlopen(file_req, timeout=60) as resp:
                    status = getattr(resp, "status", 200)
                    if status == 206 and existing > 0:
                        mode = "ab"
                    else:
                        existing = 0
                        mode = "wb"

                    expected_size = file_size
                    if expected_size <= 0:
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            expected_size = existing + int(cl)

                    with open(part_path, mode) as out_f:
                        while True:
                            chunk = resp.read(512 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            n = len(chunk)
                            existing += n
                            session_bytes += n
                            now = time.monotonic()
                            if now - last_emit >= 0.6:
                                elapsed = max(now - t0, 0.01)
                                speed_mb = (session_bytes / (1024 * 1024)) / elapsed
                                curr_total = downloaded_total + existing
                                ratio = (curr_total / total_bytes) if total_bytes > 0 else 0.5
                                pct = int(pct_start + (pct_end - pct_start) * min(1.0, ratio))
                                emit(
                                    "progress",
                                    percent=pct,
                                    stage="downloading",
                                    message=(
                                        f"魔搭社区下载 {label}: {rel_path} "
                                        f"({curr_total / (1024 * 1024):.1f} / {total_bytes / (1024 * 1024):.1f} MB · {speed_mb:.1f} MB/s)"
                                    ),
                                )
                                last_emit = now

                # Strictly verify downloaded size before accepting file
                actual_size = part_path.stat().st_size if part_path.is_file() else 0
                if expected_size > 0 and actual_size < expected_size:
                    emit(
                        "log",
                        message=(
                            f"连接中断：{rel_path} 已下载 {actual_size / (1024 * 1024):.1f} / "
                            f"{expected_size / (1024 * 1024):.1f} MB，正在断点续传（第 {attempt}/{max_retries} 次）..."
                        ),
                    )
                    time.sleep(1.5)
                    continue
                break
            except Exception as dl_err:
                if attempt >= max_retries:
                    raise RuntimeError(f"下载 {rel_path} 失败（已重试 {max_retries} 次）: {dl_err}") from dl_err
                emit("log", message=f"下载 {rel_path} 遇网络波动 ({dl_err})，正在断点续传（第 {attempt}/{max_retries} 次）...")
                time.sleep(2.0)
        else:
            raise RuntimeError(f"下载 {rel_path} 未能完整完成（文件大小不匹配），请稍后重试。")

        final_size = part_path.stat().st_size if part_path.is_file() else 0
        if file_size > 0 and final_size != file_size:
            raise RuntimeError(
                f"文件校验失败：{rel_path} 期望 {file_size} 字节，实际 {final_size} 字节，请重新点击下载。"
            )

        if target_path.exists():
            target_path.unlink()
        part_path.rename(target_path)
        downloaded_total += final_size
        emit("log", message=f"下载完成并校验通过: {rel_path} ({final_size / (1024 * 1024):.1f} MB)")

    return dest_dir


def ensure_whisper_model_ready(
    model_id: str,
    download_source: str,
    pct_start: int = 15,
    pct_end: int = 40,
) -> tuple[str, str | None, bool]:
    """Ensure WhisperX model is downloaded into models/<tier>/.

    Returns (whisper_arch_or_local_dir, download_root, local_files_only).
    """
    model_dir = get_model_dir(model_id)
    local_dir = find_local_whisper_model_dir(model_id)
    if local_dir is not None:
        emit("log", message=f"检测到本地已安装模型 [{model_id}]: {local_dir}（离线直读，无需联网）")
        return str(local_dir), str(model_dir), True

    if download_source == "modelscope":
        repo_id = MODELSCOPE_WHISPER_REPOS.get(model_id)
        if not repo_id:
            raise ValueError(f"魔搭社区暂未映射模型等级: {model_id}")
        emit(
            "progress",
            percent=pct_start,
            stage="downloading",
            message=f"本地未找到 [{model_id}]，正在通过国内魔搭社区 (ModelScope) 自动下载至 models/{model_id}/...",
        )
        download_from_modelscope(repo_id, model_dir, pct_start=pct_start, pct_end=pct_end, label=f"[{model_id}]")
        return str(model_dir), str(model_dir), True

    return model_id, str(model_dir), False


class _FallbackSentenceSplitter:
    """Offline regex fallback implementing NLTK Punkt's span_tokenize interface."""

    _BOUNDARY_RE = re.compile(r"(?<=[。！？!?；;.])\s+")

    def span_tokenize(self, text: str) -> list[tuple[int, int]]:
        if not text:
            return []
        spans: list[tuple[int, int]] = []
        pos = 0
        for match in self._BOUNDARY_RE.finditer(text):
            end = match.start()
            if end > pos:
                spans.append((pos, end))
            pos = match.end()
        if pos < len(text):
            spans.append((pos, len(text)))
        return spans or [(0, len(text))]


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_root / member.filename).resolve()
            if not target.is_relative_to(dest_root):
                continue
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, open(target, "wb") as dst:
                    dst.write(src.read())


def ensure_nltk_punkt_tab(install_fallback: bool = True) -> bool:
    """Ensure NLTK punkt_tab is cached locally under models/nltk_data/ for offline/China use."""
    NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["NLTK_DATA"] = str(NLTK_DATA_DIR)

    try:
        import nltk
    except Exception:
        return False

    nltk_dir_str = str(NLTK_DATA_DIR)
    if nltk_dir_str not in nltk.data.path:
        nltk.data.path.insert(0, nltk_dir_str)

    try:
        nltk.data.find("tokenizers/punkt_tab/english.pickle")
        return True
    except LookupError:
        pass

    # Try downloading punkt_tab.zip from China-friendly mirror first, then official GitHub
    urls = [
        "https://gh-proxy.com/https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip",
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip",
    ]
    tokenizers_dir = NLTK_DATA_DIR / "tokenizers"
    tokenizers_dir.mkdir(parents=True, exist_ok=True)
    zip_path = NLTK_DATA_DIR / "punkt_tab.zip.part"
    headers = {"User-Agent": "Mozilla/5.0 WhisperX-Studio/1.0"}

    for url in urls:
        try:
            emit("log", message=f"正在预置离线分词数据 punkt_tab ({url.split('/')[2]})...")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if len(data) > 50_000:
                zip_path.write_bytes(data)
                _safe_extract_zip(zip_path, tokenizers_dir)
                zip_path.unlink(missing_ok=True)
                nltk.data.find("tokenizers/punkt_tab/english.pickle")
                emit("log", message=f"离线分词数据 punkt_tab 已缓存至 {NLTK_DATA_DIR}")
                return True
        except Exception:
            zip_path.unlink(missing_ok=True)
            continue

    # Last attempt via NLTK built-in downloader
    try:
        if nltk.download("punkt_tab", download_dir=nltk_dir_str, quiet=True):
            nltk.data.find("tokenizers/punkt_tab/english.pickle")
            return True
    except Exception:
        pass

    if install_fallback:
        try:
            import whisperx.alignment as wx_align

            orig_load = wx_align.nltk_load

            def _patched_nltk_load(resource_url: str, *args: Any, **kwargs: Any) -> Any:
                try:
                    return orig_load(resource_url, *args, **kwargs)
                except LookupError:
                    if "punkt_tab" in str(resource_url):
                        return _FallbackSentenceSplitter()
                    raise

            wx_align.nltk_load = _patched_nltk_load
            emit("log", message="提示：未能联网获取 NLTK punkt_tab，已自动启用内置离线分句器，词级音素对齐可正常执行。")
        except Exception:
            pass
    return False


def ensure_align_model_local(language_code: str, download_source: str) -> str | None:
    """For domestic ModelScope mode, download wav2vec2 align model locally if mapped."""
    lang_dir = ALIGN_MODEL_DIR / language_code
    if lang_dir.is_dir() and (any(lang_dir.glob("*.bin")) or any(lang_dir.glob("*.safetensors"))):
        emit("log", message=f"检测到本地 [{language_code}] 音素对齐模型: {lang_dir}")
        return str(lang_dir)

    if download_source == "modelscope" and language_code in MODELSCOPE_ALIGN_REPOS:
        repo_id = MODELSCOPE_ALIGN_REPOS[language_code]
        emit("log", message=f"正在通过魔搭社区下载 [{language_code}] 音素对齐模型 ({repo_id})...")
        download_from_modelscope(repo_id, lang_dir, pct_start=72, pct_end=84, label=f"对齐模型[{language_code}]")
        return str(lang_dir)

    # For unmapped HF languages (e.g. ko) under domestic ModelScope mode,
    # automatically use HF-Mirror so downloads succeed without a VPN.
    if download_source == "modelscope" and not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    return None


def run_download_align_only(args: argparse.Namespace) -> None:
    ensure_directories()
    lang = args.language if args.language and args.language != "auto" else "zh"
    emit("progress", percent=5, stage="downloading", message=f"准备下载 [{lang}] 音素级对齐模型至 models/align/{lang}/...")

    local_align_path = ensure_align_model_local(lang, args.download_source)
    if local_align_path:
        emit("progress", percent=100, stage="done", message=f"[{lang}] 音素对齐模型已就绪: {local_align_path}")
        emit("done", language=lang, align_dir=local_align_path)
        return

    import whisperx

    device, _ = resolve_device_and_compute(args.device, args.compute_type)
    whisperx.load_align_model(language_code=lang, device=device, model_dir=str(ALIGN_MODEL_DIR))
    emit("progress", percent=100, stage="done", message=f"[{lang}] 音素对齐模型已下载完成。")
    emit("done", language=lang, align_dir=str(ALIGN_MODEL_DIR))


def run_download_only(args: argparse.Namespace) -> None:
    import whisperx

    model_dir = get_model_dir(args.model)
    device, compute_type = resolve_device_and_compute(args.device, args.compute_type)
    emit("progress", percent=8, stage="downloading", message=f"准备下载 WhisperX 模型 [{args.model}] 到目录: {model_dir}")

    arch, dl_root, local_only = ensure_whisper_model_ready(
        args.model, args.download_source, pct_start=12, pct_end=88
    )

    emit("progress", percent=92, stage="verify", message=f"正在校验加载模型 [{args.model}]...")
    try:
        model = whisperx.load_model(
            arch,
            device=device,
            compute_type=compute_type,
            download_root=dl_root,
            local_files_only=local_only,
        )
    except Exception as first_err:
        if args.download_source == "hf_mirror" and args.model in MODELSCOPE_WHISPER_REPOS:
            emit("log", message=f"HF-Mirror 连接失败 ({first_err})，自动切换至国内魔搭社区 (ModelScope) 下载...")
            arch, dl_root, local_only = ensure_whisper_model_ready(
                args.model, "modelscope", pct_start=20, pct_end=90
            )
            model = whisperx.load_model(
                arch,
                device=device,
                compute_type=compute_type,
                download_root=dl_root,
                local_files_only=True,
            )
        else:
            raise

    del model
    gc.collect()
    emit("progress", percent=100, stage="done", message=f"模型 [{args.model}] 已成功下载并保存至 {model_dir}")
    emit("done", model=args.model, model_dir=str(model_dir))


def run_alignment(args: argparse.Namespace) -> None:
    import torch
    import whisperx

    ensure_directories()
    model_dir = get_model_dir(args.model)
    device, compute_type = resolve_device_and_compute(args.device, args.compute_type)

    emit(
        "progress",
        percent=5,
        stage="init",
        message=f"初始化环境: device={device}, compute_type={compute_type}, model={args.model}, source={args.download_source}",
    )

    # Read reference text if provided and pre-segment into readable subtitle lines
    ref_text = ""
    if args.text_file and Path(args.text_file).exists():
        ref_text = Path(args.text_file).read_text(encoding="utf-8", errors="replace").strip()

    max_chars = max(0, int(getattr(args, "max_chars", DEFAULT_MAX_CHARS)))
    strip_trailing_punct = bool(getattr(args, "strip_trailing_punct", False))
    user_sentences = (
        split_reference_sentences(
            ref_text,
            max_chars=max_chars,
            strip_trailing_punct=strip_trailing_punct,
        )
        if ref_text
        else []
    )
    if user_sentences:
        limit_desc = f"单条上限 {max_chars} 字" if max_chars > 0 else "按原始换行"
        emit("log", message=f"预断句完成：共切分为 {len(user_sentences)} 条字幕（{limit_desc}）。")

    emit("progress", percent=10, stage="audio", message=f"正在加载音视频文件: {Path(args.audio).name}")
    audio = whisperx.load_audio(args.audio)
    sample_rate = 16000
    audio_duration = round(len(audio) / sample_rate, 3)
    emit("log", message=f"音频加载完成，总时长 {audio_duration:.2f} 秒。")

    language = None if args.language == "auto" else args.language
    chunk_groups: list[list[dict[str, Any]]] | None = None
    mapped_user_segments: list[dict[str, Any]] = []

    if args.mode == "direct" and user_sentences:
        emit("progress", percent=35, stage="mapping", message="使用直接强制对齐模式，按文本比例划分时间窗口...")
        mapped_user_segments = proportional_segments(user_sentences, audio_duration)
        segments_to_align, chunk_groups = build_alignment_chunks(mapped_user_segments, audio_duration)
        detected_lang = language or detect_language_from_text(ref_text)
    else:
        arch, dl_root, local_only = ensure_whisper_model_ready(
            args.model, args.download_source, pct_start=15, pct_end=40
        )
        emit(
            "progress",
            percent=42,
            stage="model",
            message=f"正在加载 WhisperX [{args.model}] 模型...",
        )
        try:
            model = whisperx.load_model(
                arch,
                device=device,
                compute_type=compute_type,
                download_root=dl_root,
                language=language,
                local_files_only=local_only,
            )
        except Exception as first_err:
            if args.download_source == "hf_mirror" and args.model in MODELSCOPE_WHISPER_REPOS:
                emit("log", message=f"HF-Mirror 连接失败 ({first_err})，自动切换至国内魔搭社区 (ModelScope) 下载...")
                arch, dl_root, local_only = ensure_whisper_model_ready(
                    args.model, "modelscope", pct_start=18, pct_end=40
                )
                model = whisperx.load_model(
                    arch,
                    device=device,
                    compute_type=compute_type,
                    download_root=dl_root,
                    language=language,
                    local_files_only=True,
                )
            else:
                raise

        emit("progress", percent=50, stage="transcribe", message="正在运行 WhisperX 语音识别与时间锚点提取...")
        batch_size = args.batch_size if device == "cuda" else min(args.batch_size, 4)
        asr_result = model.transcribe(audio, batch_size=batch_size, language=language)
        detected_lang = language or asr_result.get("language") or (
            detect_language_from_text(ref_text) if ref_text else "zh"
        )
        asr_segments = asr_result.get("segments", [])
        emit("log", message=f"识别完成，检测语言: {detected_lang}，提取到 {len(asr_segments)} 个语音片段。")

        # Release ASR model memory before loading wav2vec2 align model
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        if user_sentences:
            emit(
                "progress",
                percent=65,
                stage="mapping",
                message=f"正在将预断句后的 {len(user_sentences)} 条文本映射至语音时间轴...",
            )
            mapped_user_segments = map_user_sentences_to_asr(user_sentences, asr_segments, audio_duration)
            segments_to_align, chunk_groups = build_alignment_chunks(mapped_user_segments, audio_duration)
            emit(
                "log",
                message=f"已将 {len(user_sentences)} 条短句聚合为 {len(segments_to_align)} 个连续音素对齐窗口，避免断句边界截断。",
            )
        else:
            segments_to_align = asr_segments

    # Run WhisperX wav2vec2 phoneme-level forced alignment
    emit(
        "progress",
        percent=72,
        stage="align_model",
        message=f"正在准备 [{detected_lang}] 音素级对齐模型（存储于 models/align/）...",
    )
    try:
        ensure_nltk_punkt_tab(install_fallback=True)
        local_align_path = ensure_align_model_local(detected_lang, args.download_source)
        align_model, metadata = whisperx.load_align_model(
            language_code=detected_lang,
            device=device,
            model_name=local_align_path,
            model_dir=str(ALIGN_MODEL_DIR),
            model_cache_only=bool(local_align_path),
        )
        emit("progress", percent=88, stage="aligning", message="正在执行 WhisperX 词级强制音文对齐...")
        aligned = whisperx.align(
            segments_to_align,
            align_model,
            metadata,
            audio,
            device,
            return_char_alignments=False,
        )
        del align_model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    except Exception as align_err:
        emit(
            "log",
            message=f"警告：音素级对齐模型执行异常 ({align_err})，已回退至句级时间锚点结果。",
        )
        aligned = {"segments": mapped_user_segments if mapped_user_segments else segments_to_align}
        chunk_groups = None

    # Slice continuous aligned chunks back into exact pre-segmented user sentences
    if chunk_groups is not None:
        raw_aligned_chunks = aligned.get("segments", [])
        if len(raw_aligned_chunks) == len(chunk_groups):
            sliced_segments: list[dict[str, Any]] = []
            for aligned_chunk, orig_group in zip(raw_aligned_chunks, chunk_groups):
                targets = [g["text"] for g in orig_group]
                fallbacks = [(float(g.get("raw_start", g["start"])), float(g.get("raw_end", g["end"]))) for g in orig_group]
                sliced_segments.extend(slice_aligned_chunk_to_sentences(aligned_chunk, targets, fallbacks))
            aligned = {"segments": sliced_segments}
        else:
            # Defensive fallback if whisperx altered segment count
            all_words = []
            for seg in raw_aligned_chunks:
                all_words.extend(seg.get("words") or [])
            merged_chunk = {
                "start": float(raw_aligned_chunks[0].get("start", 0.0)) if raw_aligned_chunks else 0.0,
                "end": float(raw_aligned_chunks[-1].get("end", audio_duration)) if raw_aligned_chunks else audio_duration,
                "words": all_words,
            }
            fallbacks = [(float(g.get("raw_start", g["start"])), float(g.get("raw_end", g["end"]))) for g in mapped_user_segments]
            aligned = {"segments": slice_aligned_chunk_to_sentences(merged_chunk, user_sentences, fallbacks)}

    final_segments = normalize_output_segments(aligned)

    # For pure ASR mode (no reference text), also split overly long aligned segments cleanly
    if not user_sentences and (max_chars > 0 or strip_trailing_punct):
        final_segments = normalize_output_segments(
            {"segments": resplit_asr_segments(final_segments, max_chars=max_chars, strip_trailing_punct=strip_trailing_punct)}
        )

    output_payload = {
        "language": detected_lang,
        "duration": audio_duration,
        "model": args.model,
        "device": device,
        "has_reference_text": bool(user_sentences),
        "max_chars": max_chars,
        "segments": final_segments,
    }

    if args.output:
        Path(args.output).write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    emit("progress", percent=100, stage="done", message=f"音文对齐完成！共生成 {len(final_segments)} 条字幕。")
    emit("done", result=output_payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="WhisperX Audio-Text Alignment Worker")
    parser.add_argument("--download-only", action="store_true", help="Only download the selected WhisperX model")
    parser.add_argument("--download-align-only", action="store_true", help="Only download the wav2vec2 align model")
    parser.add_argument("--prepare-nltk", action="store_true", help="Pre-download NLTK punkt_tab for offline use")
    parser.add_argument("--audio", type=str, default="", help="Path to audio/video file")
    parser.add_argument("--text-file", type=str, default="", help="Path to UTF-8 reference text file")
    parser.add_argument("--output", type=str, default="", help="Path to output JSON file")
    parser.add_argument("--model", type=str, default="base", help="WhisperX model tier (tiny/base/small/...)")
    parser.add_argument("--language", type=str, default="auto", help="Language code or auto")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--compute-type", type=str, default="auto", help="auto, int8, float16, float32")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for transcription")
    parser.add_argument("--mode", type=str, default="asr_align", choices=["asr_align", "direct"])
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="Max visual chars per subtitle line before alignment (0 = keep original line breaks only)",
    )
    parser.add_argument(
        "--strip-trailing-punct",
        action="store_true",
        help="Strip trailing weak punctuation (commas/periods/semicolons) from each segmented subtitle",
    )
    parser.add_argument(
        "--download-source",
        type=str,
        default="modelscope",
        choices=["modelscope", "hf_mirror", "huggingface"],
        help="Model download source",
    )
    parser.add_argument("--hf-mirror", type=str, default="", help="Optional HuggingFace mirror URL")
    parser.add_argument("--proxy", type=str, default="", help="Optional HTTP/HTTPS proxy URL")
    args = parser.parse_args()

    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy
    if args.download_source == "hf_mirror":
        os.environ["HF_ENDPOINT"] = args.hf_mirror or "https://hf-mirror.com"
    elif args.hf_mirror:
        os.environ["HF_ENDPOINT"] = args.hf_mirror
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    try:
        if args.prepare_nltk:
            ensure_directories()
            ok = ensure_nltk_punkt_tab(install_fallback=False)
            emit("done", nltk_ready=ok, nltk_dir=str(NLTK_DATA_DIR))
        elif args.download_align_only:
            run_download_align_only(args)
        elif args.download_only:
            run_download_only(args)
        else:
            if not args.audio or not Path(args.audio).exists():
                raise FileNotFoundError(f"未找到音视频文件: {args.audio}")
            run_alignment(args)
    except Exception as exc:
        emit("error", message=str(exc), detail=traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
