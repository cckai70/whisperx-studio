/* WhisperX Studio Frontend Controller */

const state = {
  theme: "dark",
  env: null,
  models: [],
  selectedModel: "base",
  media: null, // { media_id, filename, size, media_type, url }
  segments: [],
  activeSegmentIdx: -1,
  activeWordKey: "",
  activeJobId: null,
  activeRecordId: null,
  activeEventSource: null,
  installEventSource: null,
  editingSegId: null,
  preSplitTextBackup: null,
};

const $ = (id) => document.getElementById(id);

/* ============================================================================
   Theme Management (Dark / Light)
   ============================================================================ */
function initTheme() {
  const saved = localStorage.getItem("whisperx_theme");
  const prefersLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
  applyTheme(saved || (prefersLight ? "light" : "dark"));
}

function applyTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("whisperx_theme", theme);
  $("themeIconSun").classList.toggle("hidden", theme === "dark");
  $("themeIconMoon").classList.toggle("hidden", theme === "light");
  $("themeLabel").textContent = theme === "dark" ? "深色" : "浅色";
}

/* ============================================================================
   Toast & Utilities
   ============================================================================ */
function toast(message, type = "info") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("toastContainer").appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(val >= 100 || idx === 0 ? 0 : 1)} ${units[idx]}`;
}

function formatTimeShort(sec) {
  if (!Number.isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
}

function formatTimeSrt(sec) {
  const ms = Math.max(0, Math.round(sec * 1000));
  const h = Math.floor(ms / 3600000);
  const m = Math.floor((ms % 3600000) / 60000);
  const s = Math.floor((ms % 60000) / 1000);
  const rem = ms % 1000;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")},${String(rem).padStart(3, "0")}`;
}

function formatTimeVtt(sec) {
  return formatTimeSrt(sec).replace(",", ".");
}

function formatTimeLrc(sec) {
  const cs = Math.max(0, Math.round(sec * 100));
  const m = Math.floor(cs / 6000);
  const s = Math.floor((cs % 6000) / 100);
  const rem = cs % 100;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(rem).padStart(2, "0")}`;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getActiveMediaEl() {
  if (!state.media) return null;
  return state.media.media_type === "video" ? $("videoPlayer") : $("audioPlayer");
}

/* ============================================================================
   Environment Status & One-Click Installer
   ============================================================================ */
async function fetchEnvStatus(forceRefresh = false) {
  try {
    const url = forceRefresh ? "/api/env/status?refresh=1" : "/api/env/status";
    const res = await fetch(url);
    const env = await res.json();
    state.env = env;
    renderEnvStatus(env);
    if (env.installing && env.install_job_id) {
      attachInstallStream(env.install_job_id);
    }
  } catch (err) {
    $("envStatusText").textContent = "后端连接失败";
  }
}

function renderEnvStatus(env) {
  const pill = $("envStatusBtn");
  const text = $("envStatusText");
  const banner = $("envBanner");
  const bannerBadge = $("envBannerBadge");
  const bannerText = $("envBannerText");
  const bannerBtn = $("bannerInstallBtn");
  const pyCompat = env.python_compatible !== false;
  const pyVer = env.python_version || "未知";
  const pyRec = env.python_recommended || "Python 3.10 – 3.12";

  pill.classList.remove("env-checking", "env-ready", "env-missing", "env-danger");
  banner.classList.remove("env-banner-danger");

  if (!pyCompat) {
    if (env.ready) {
      pill.classList.add("env-missing");
      const hw = env.cuda_available ? "CUDA GPU" : "CPU";
      text.textContent = `WhisperX 就绪 (${hw} · Python ${pyVer} 不兼容)`;
    } else {
      pill.classList.add("env-danger");
      text.textContent = `Python ${pyVer} 不兼容`;
    }
    banner.classList.remove("hidden");
    banner.classList.add("env-banner-danger");
    bannerBadge.textContent = "Python 版本不兼容";
    bannerText.textContent = env.python_warning || `当前 Python ${pyVer} 不在推荐兼容范围 (${pyRec}) 内，建议安装 Python 3.11 或 3.12 后重启。`;
    bannerBtn.textContent = "查看环境详情";
  } else if (env.ready) {
    pill.classList.add("env-ready");
    const hw = env.cuda_available ? "CUDA GPU" : "CPU";
    text.textContent = `WhisperX 就绪 (${hw})`;
    if (env.ffmpeg_available === false) {
      banner.classList.remove("hidden");
      bannerBadge.textContent = "缺少 FFmpeg";
      bannerText.textContent = "未检测到 FFmpeg 解码器，音视频对齐将无法读取媒体文件。Windows 可在终端执行 winget install Gyan.FFmpeg 后重启工作台。";
      bannerBtn.textContent = "查看环境详情";
    } else {
      banner.classList.add("hidden");
    }
  } else {
    pill.classList.add("env-missing");
    text.textContent = "未安装 WhisperX 环境";
    banner.classList.remove("hidden");
    bannerBadge.textContent = "首次使用";
    bannerText.textContent = "尚未检测到 WhisperX 运行环境，点击右侧按钮即可在独立虚拟环境 (.venv) 中一键自动安装。";
    bannerBtn.textContent = "一键安装 WhisperX 环境";
  }

  // Modal Python compatibility alert box
  const pyAlert = $("pythonCompatAlert");
  const pyAlertText = $("pythonCompatAlertText");
  if (!pyCompat) {
    pyAlert.classList.remove("hidden");
    const fixHint = env.venv_exists
      ? "若已安装 Python 3.11 / 3.12，请先删除项目目录下的 .venv 文件夹，再使用兼容版本的 Python 重新启动并安装。"
      : "请前往 python.org 安装 Python 3.11 或 3.12（勾选 Add python.exe to PATH），然后重启本程序。";
    pyAlertText.textContent = `${env.python_warning || `当前 Python ${pyVer} 不兼容（需 ${pyRec}）。`} ${fixHint}`;
  } else {
    pyAlert.classList.add("hidden");
  }

  // Modal diagnostic grid
  const alignInfo = env.align_models || { installed: false, languages: [] };
  const alignSummary = alignInfo.installed
    ? "已安装 (" + alignInfo.languages.map((x) => `${x.lang} · ${formatBytes(x.size_bytes)}`).join(", ") + ")"
    : "未安装（点击下方按钮一并下载）";

  const runtimeTag = env.runtime_managed ? "内置免安装 " : "";
  const pyStatusText = pyCompat
    ? `${runtimeTag}Python ${pyVer} · 兼容 (${pyRec.replace(/^Python\s*/i, "")})`
    : `Python ${pyVer} · 不兼容 (需 ${pyRec.replace(/^Python\s*/i, "")})`;

  $("envDetailGrid").innerHTML = `
    <div class="env-kv">
      <div class="env-kv-label">Python 运行版本</div>
      <div class="env-kv-val ${pyCompat ? "env-ok" : "env-danger-val"}">${escapeHtml(pyStatusText)}</div>
    </div>
    <div class="env-kv">
      <div class="env-kv-label">WhisperX 状态</div>
      <div class="env-kv-val ${env.ready ? "env-ok" : "env-warn"}">${env.ready ? "已安装 (" + escapeHtml(env.whisperx_version || "OK") + ")" : "未安装"}</div>
    </div>
    <div class="env-kv">
      <div class="env-kv-label">PyTorch / 加速</div>
      <div class="env-kv-val">${env.torch_version ? escapeHtml(env.torch_version) + (env.cuda_available ? " · CUDA" : " · CPU") : "未安装"}</div>
    </div>
    <div class="env-kv">
      <div class="env-kv-label">显卡硬件检测</div>
      <div class="env-kv-val">${env.nvidia_gpu_detected ? escapeHtml(env.gpu_name) : "未检测到 NVIDIA GPU (将使用 CPU)"}</div>
    </div>
    <div class="env-kv">
      <div class="env-kv-label">FFmpeg 解码器</div>
      <div class="env-kv-val ${env.ffmpeg_available ? "env-ok" : "env-warn"}">${env.ffmpeg_available ? "已就绪" : "未检测到 FFmpeg"}</div>
    </div>
    <div class="env-kv">
      <div class="env-kv-label">音素对齐模型 (models/align/)</div>
      <div class="env-kv-val ${alignInfo.installed ? "env-ok" : "env-warn"}">${escapeHtml(alignSummary)}</div>
    </div>
  `;
}

function openInstallModal() {
  $("installModal").classList.remove("hidden");
  fetchEnvStatus(true);
}

function closeInstallModal() {
  $("installModal").classList.add("hidden");
}

async function startOneClickInstall() {
  if (state.env && state.env.python_compatible === false) {
    const ok = window.confirm(
      `${state.env.python_warning || "当前 Python 版本不兼容（推荐 Python 3.10 – 3.12）。"}\n\n继续安装极有可能失败，确定仍要强制尝试安装吗？`
    );
    if (!ok) return;
  }

  const btn = $("runInstallBtn");
  btn.disabled = true;
  $("installProgressWrap").classList.remove("hidden");
  $("installLogConsole").textContent = "";
  $("installProgressMsg").textContent = "正在启动安装任务...";
  $("installProgressPct").textContent = "5%";
  $("installProgressFill").style.width = "5%";

  try {
    const res = await fetch("/api/env/install", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        device_mode: $("installDeviceMode").value,
        pip_mirror: $("installPipMirror").value,
        align_lang: $("installAlignLang").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "启动安装失败");
    attachInstallStream(data.job_id);
  } catch (err) {
    toast(err.message, "error");
    btn.disabled = false;
  }
}

function attachInstallStream(jobId) {
  if (state.installEventSource) state.installEventSource.close();
  $("installProgressWrap").classList.remove("hidden");
  $("runInstallBtn").disabled = true;

  const es = new EventSource(`/api/jobs/${jobId}/stream`);
  state.installEventSource = es;

  es.addEventListener("progress", (e) => {
    const d = JSON.parse(e.data);
    $("installProgressMsg").textContent = d.message || "";
    const pct = Math.min(100, Math.max(0, d.percent || 0));
    $("installProgressPct").textContent = `${pct}%`;
    $("installProgressFill").style.width = `${pct}%`;
  });

  es.addEventListener("log", (e) => {
    const d = JSON.parse(e.data);
    const box = $("installLogConsole");
    box.textContent += (d.message || "") + "\n";
    box.scrollTop = box.scrollHeight;
  });

  es.addEventListener("done", () => {
    es.close();
    $("runInstallBtn").disabled = false;
    toast("WhisperX 运行环境安装完成！", "success");
    fetchEnvStatus();
  });

  es.addEventListener("error", (e) => {
    if (e.data) {
      const d = JSON.parse(e.data);
      const box = $("installLogConsole");
      box.textContent += `\n[错误] ${d.message}\n`;
      box.scrollTop = box.scrollHeight;
      toast(`安装失败: ${d.message}`, "error");
    }
    es.close();
    $("runInstallBtn").disabled = false;
    fetchEnvStatus();
  });
}

/* ============================================================================
   Model Tiers (Separate Directories)
   ============================================================================ */
async function fetchModels() {
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    state.models = data.models || [];
    renderModelGrid();
    renderLanguages(data.languages || []);
  } catch (err) {
    toast("加载模型目录失败", "error");
  }
}

function renderLanguages(languages) {
  const sel = $("languageSelect");
  const prev = sel.value || "auto";
  sel.innerHTML = languages
    .map((l) => `<option value="${escapeHtml(l.code)}">${escapeHtml(l.label)}</option>`)
    .join("");
  sel.value = prev;
}

function renderModelGrid() {
  const grid = $("modelGrid");
  grid.innerHTML = state.models
    .map((m) => {
      const selected = m.id === state.selectedModel;
      const badgeHtml = m.installed
        ? `<span class="model-badge installed">已安装</span>`
        : "";
      return `
        <button type="button" class="model-card ${selected ? "selected" : ""}" data-model="${escapeHtml(m.id)}" title="${escapeHtml(m.desc)}">
          <div class="model-card-top">
            <span class="model-name">${escapeHtml(m.name)}</span>
            ${badgeHtml}
          </div>
          <div class="model-meta">${escapeHtml(m.size_hint)} · ${escapeHtml(m.speed)}</div>
        </button>
      `;
    })
    .join("");

  grid.querySelectorAll(".model-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedModel = card.dataset.model;
      renderModelGrid();
    });
  });

  const current = state.models.find((m) => m.id === state.selectedModel);
  if (current) {
    $("selectedModelDir").textContent = current.dir;
    const dlBtn = $("downloadModelBtn");
    if (current.installed) {
      dlBtn.textContent = "已安装（重新校验）";
    } else {
      dlBtn.textContent = "提前下载此模型";
    }
  }
}

async function downloadSelectedModel() {
  if (!state.env || !state.env.ready) {
    openInstallModal();
    toast("请先一键安装 WhisperX 运行环境", "info");
    return;
  }
  const downloadSource = $("downloadSourceSelect").value;
  setJobRunningUI(true, `准备下载模型 [${state.selectedModel}]...`);

  try {
    const res = await fetch("/api/models/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: state.selectedModel,
        download_source: downloadSource,
        hf_mirror: downloadSource === "hf_mirror" ? "https://hf-mirror.com" : "",
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "下载启动失败");
    attachJobStream(data.job_id, () => {
      toast(`模型 [${state.selectedModel}] 下载完成！`, "success");
      fetchModels();
    });
  } catch (err) {
    setJobRunningUI(false);
    toast(err.message, "error");
  }
}

/* ============================================================================
   Media Upload (Drag & Drop / File Picker)
   ============================================================================ */
async function handleMediaFile(file) {
  if (!file) return;
  toast(`正在上传 ${file.name}...`, "info");

  try {
    const url = `/api/upload/media?filename=${encodeURIComponent(file.name)}`;
    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Filename": encodeURIComponent(file.name),
      },
      body: file,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "上传失败");

    state.media = data;
    renderLoadedMedia(data);
    toast(`已加载 ${data.filename}`, "success");
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderLoadedMedia(media) {
  $("mediaEmptyState").classList.add("hidden");
  $("mediaLoadedState").classList.remove("hidden");
  $("mediaTypeBadge").textContent = media.media_type === "video" ? "VIDEO" : "AUDIO";
  $("mediaFileName").textContent = media.filename;
  $("mediaFileSize").textContent = formatBytes(media.size);

  // Configure player stage
  $("playerEmpty").classList.add("hidden");
  const vWrap = $("videoContainer");
  const aWrap = $("audioContainer");
  const vEl = $("videoPlayer");
  const aEl = $("audioPlayer");

  vEl.pause();
  aEl.pause();

  if (media.media_type === "video") {
    aWrap.classList.add("hidden");
    vWrap.classList.remove("hidden");
    vEl.src = media.url;
    vEl.load();
  } else {
    vWrap.classList.add("hidden");
    aWrap.classList.remove("hidden");
    aEl.src = media.url;
    aEl.load();
  }

  $("transportBar").classList.remove("disabled");
  $("playPauseBtn").textContent = "播放";
  $("currentTimeLabel").textContent = "00:00.0";
  $("durationLabel").textContent = "00:00.0";
  $("seekSlider").value = 0;
}

function clearMedia() {
  const active = getActiveMediaEl();
  if (active) {
    active.pause();
    active.removeAttribute("src");
  }
  state.media = null;
  $("mediaFileInput").value = "";
  $("mediaEmptyState").classList.remove("hidden");
  $("mediaLoadedState").classList.add("hidden");
  $("videoContainer").classList.add("hidden");
  $("audioContainer").classList.add("hidden");
  $("playerEmpty").classList.remove("hidden");
  $("transportBar").classList.add("disabled");
}

/* ============================================================================
   Text Input & Pre-Alignment Smart Segmentation
   ============================================================================ */
function updateTextStats() {
  const val = $("referenceText").value;
  const chars = val.replace(/\s/g, "").length;
  const lines = val.trim() ? val.trim().split(/\r?\n/).filter((l) => l.trim()).length : 0;
  $("textStats").textContent = `${chars} 字 · ${lines} 行`;
}

function initSplitSettings() {
  const savedPreset = localStorage.getItem("whisperx_split_preset");
  const savedCustom = localStorage.getItem("whisperx_custom_max_chars");
  const savedStrip = localStorage.getItem("whisperx_strip_punct");

  if (savedCustom && Number.isFinite(Number(savedCustom))) {
    $("customMaxCharsInput").value = String(Math.min(80, Math.max(6, Number(savedCustom))));
  }
  if (savedPreset && Array.from($("splitPresetSelect").options).some((o) => o.value === savedPreset)) {
    $("splitPresetSelect").value = savedPreset;
  }
  if (savedStrip === "1") {
    $("stripPunctToggle").checked = true;
  }
  syncSplitPresetUI();
}

function syncSplitPresetUI() {
  const isCustom = $("splitPresetSelect").value === "custom";
  $("customMaxCharsInput").classList.toggle("hidden", !isCustom);
}

function saveSplitSettings() {
  localStorage.setItem("whisperx_split_preset", $("splitPresetSelect").value);
  localStorage.setItem("whisperx_custom_max_chars", $("customMaxCharsInput").value);
  localStorage.setItem("whisperx_strip_punct", $("stripPunctToggle").checked ? "1" : "0");
}

function getSplitOptions() {
  const preset = $("splitPresetSelect").value;
  let maxChars = 20;
  if (preset === "custom") {
    const parsed = parseInt($("customMaxCharsInput").value, 10);
    maxChars = Number.isFinite(parsed) ? Math.min(80, Math.max(6, parsed)) : 20;
  } else {
    const parsed = parseInt(preset, 10);
    maxChars = Number.isFinite(parsed) ? Math.max(0, parsed) : 20;
  }
  return {
    max_chars: maxChars,
    strip_trailing_punct: $("stripPunctToggle").checked,
  };
}

function applySplitOptionsToUI(maxChars, stripTrailingPunct) {
  if (typeof maxChars === "number" && Number.isFinite(maxChars)) {
    const strVal = String(maxChars);
    const presetSel = $("splitPresetSelect");
    const hasPreset = Array.from(presetSel.options).some((o) => o.value === strVal && o.value !== "custom");
    if (hasPreset) {
      presetSel.value = strVal;
    } else {
      presetSel.value = "custom";
      $("customMaxCharsInput").value = String(Math.min(80, Math.max(6, maxChars)));
    }
    syncSplitPresetUI();
  }
  if (typeof stripTrailingPunct === "boolean") {
    $("stripPunctToggle").checked = stripTrailingPunct;
  }
  saveSplitSettings();
}

function resetSplitUndo() {
  state.preSplitTextBackup = null;
  $("undoSplitBtn").classList.add("hidden");
}

async function smartSplitReferenceText() {
  const textarea = $("referenceText");
  const rawText = textarea.value;
  if (!rawText.trim()) {
    toast("请先输入、粘贴或导入参考文本", "info");
    return;
  }

  const { max_chars, strip_trailing_punct } = getSplitOptions();
  if (max_chars === 0 && !strip_trailing_punct) {
    toast("当前选择了「不自动断句（仅按换行）」，请先选择断句字数上限", "info");
    return;
  }

  const btn = $("smartSplitBtn");
  btn.disabled = true;
  try {
    const res = await fetch("/api/text/split", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: rawText,
        max_chars,
        strip_trailing_punct,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "智能断句失败");

    if (state.preSplitTextBackup === null) {
      state.preSplitTextBackup = rawText;
    }
    textarea.value = data.text || "";
    updateTextStats();
    $("undoSplitBtn").classList.remove("hidden");
    const limitLabel = max_chars > 0 ? `单条 ≤ ${max_chars} 字` : "按换行清理";
    toast(`智能断句完成：共切分为 ${data.count} 条字幕（${limitLabel}），可预览微调后开始对齐`, "success");
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
}

function undoSmartSplit() {
  if (state.preSplitTextBackup === null) return;
  $("referenceText").value = state.preSplitTextBackup;
  resetSplitUndo();
  updateTextStats();
  toast("已还原为智能断句前的文本", "info");
}

async function loadTextFile(file) {
  if (!file) return;
  try {
    const content = await file.text();
    $("referenceText").value = content;
    resetSplitUndo();
    updateTextStats();
    toast(`已导入文本文件: ${file.name}`, "success");
  } catch (err) {
    toast("读取文本文件失败", "error");
  }
}

/* ============================================================================
   Alignment Job Execution & SSE Streaming
   ============================================================================ */
function setJobRunningUI(running, initialMsg = "") {
  $("startAlignBtn").classList.toggle("hidden", running);
  $("cancelJobBtn").classList.toggle("hidden", !running);
  $("downloadModelBtn").disabled = running;

  if (running) {
    $("progressBox").classList.remove("hidden");
    $("progressMessage").textContent = initialMsg || "正在执行...";
    $("progressPercent").textContent = "2%";
    $("progressFill").style.width = "2%";
    $("alignLogOutput").textContent = "";
  }
}

async function startAlignment() {
  if (!state.media) {
    toast("请先拖拽或上传 MP3 / MP4 音视频文件", "error");
    return;
  }
  if (!state.env || !state.env.ready) {
    openInstallModal();
    toast("尚未安装 WhisperX 运行环境，请先一键安装", "info");
    return;
  }
  if (state.env.ffmpeg_available === false) {
    openInstallModal();
    toast("未检测到 FFmpeg，请先安装 FFmpeg（如 winget install Gyan.FFmpeg）并重启工作台", "error");
    return;
  }

  const downloadSource = $("downloadSourceSelect").value;
  const splitOpts = getSplitOptions();
  setJobRunningUI(true, "正在启动 WhisperX 音文对齐任务...");

  try {
    const res = await fetch("/api/align", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        media_id: state.media.media_id,
        text: $("referenceText").value,
        model: state.selectedModel,
        language: $("languageSelect").value,
        device: $("deviceSelect").value,
        mode: $("modeSelect").value,
        max_chars: splitOpts.max_chars,
        strip_trailing_punct: splitOpts.strip_trailing_punct,
        download_source: downloadSource,
        hf_mirror: downloadSource === "hf_mirror" ? "https://hf-mirror.com" : "",
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "启动对齐失败");

    attachJobStream(data.job_id, (payload) => {
      const result = payload.result || payload;
      state.segments = result.segments || [];
      state.activeRecordId = data.job_id;
      state.activeSegmentIdx = -1;
      renderSubtitleList();
      fetchModels(); // Refresh installed model badges if auto-downloaded
      toast(`音文对齐完成！共生成 ${state.segments.length} 条字幕，可点击播放验证。`, "success");
    });
  } catch (err) {
    setJobRunningUI(false);
    toast(err.message, "error");
  }
}

function attachJobStream(jobId, onDone) {
  if (state.activeEventSource) state.activeEventSource.close();
  state.activeJobId = jobId;

  const es = new EventSource(`/api/jobs/${jobId}/stream`);
  state.activeEventSource = es;

  es.addEventListener("progress", (e) => {
    const d = JSON.parse(e.data);
    $("progressMessage").textContent = d.message || "";
    const pct = Math.min(100, Math.max(0, d.percent || 0));
    $("progressPercent").textContent = `${pct}%`;
    $("progressFill").style.width = `${pct}%`;
  });

  es.addEventListener("log", (e) => {
    const d = JSON.parse(e.data);
    const log = $("alignLogOutput");
    log.textContent += (d.message || "") + "\n";
    log.scrollTop = log.scrollHeight;
  });

  es.addEventListener("done", (e) => {
    const d = JSON.parse(e.data);
    es.close();
    state.activeJobId = null;
    setJobRunningUI(false);
    if (onDone) onDone(d);
  });

  es.addEventListener("cancelled", () => {
    es.close();
    state.activeJobId = null;
    setJobRunningUI(false);
    toast("任务已取消", "info");
  });

  es.addEventListener("error", (e) => {
    if (e.data) {
      const d = JSON.parse(e.data);
      const log = $("alignLogOutput");
      log.textContent += `\n[错误] ${d.message}\n${d.detail || ""}\n`;
      log.scrollTop = log.scrollHeight;
      toast(`执行失败: ${d.message}`, "error");
    }
    es.close();
    state.activeJobId = null;
    setJobRunningUI(false);
  });
}

async function cancelActiveJob() {
  if (!state.activeJobId) return;
  try {
    await fetch(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
  } catch (err) {
    // ignore
  }
}

/* ============================================================================
   Playback Verification & Live Karaoke Subtitles
   ============================================================================ */
function bindMediaElementEvents(el) {
  el.addEventListener("loadedmetadata", () => {
    const dur = el.duration || 0;
    $("seekSlider").max = dur;
    $("durationLabel").textContent = formatTimeShort(dur);
  });

  el.addEventListener("play", () => {
    $("playPauseBtn").textContent = "暂停";
    $("audioVisualizer").classList.add("playing");
  });

  el.addEventListener("pause", () => {
    $("playPauseBtn").textContent = "播放";
    $("audioVisualizer").classList.remove("playing");
  });

  el.addEventListener("timeupdate", () => {
    const t = el.currentTime || 0;
    $("currentTimeLabel").textContent = formatTimeShort(t);
    $("seekSlider").value = t;

    // Single-line loop verification mode
    if ($("loopLineToggle").checked && state.activeSegmentIdx >= 0) {
      const seg = state.segments[state.activeSegmentIdx];
      if (seg && t >= seg.end) {
        el.currentTime = seg.start;
        return;
      }
    }

    syncSubtitlesAtTime(t);
  });
}

function syncSubtitlesAtTime(t) {
  if (!state.segments.length) return;

  let foundIdx = -1;
  for (let i = 0; i < state.segments.length; i++) {
    const s = state.segments[i];
    if (t >= s.start && t <= s.end) {
      foundIdx = i;
      break;
    }
  }

  const seg = foundIdx >= 0 ? state.segments[foundIdx] : null;
  renderLiveSubtitleOverlay(seg, t);

  if (foundIdx !== state.activeSegmentIdx) {
    const prevEl = document.querySelector(`.sub-item[data-idx="${state.activeSegmentIdx}"]`);
    if (prevEl) prevEl.classList.remove("active");

    state.activeSegmentIdx = foundIdx;
    if (foundIdx >= 0) {
      const currEl = document.querySelector(`.sub-item[data-idx="${foundIdx}"]`);
      if (currEl) {
        currEl.classList.add("active");
        currEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  }

  // Highlight active word chip in timeline
  if (seg && seg.words && seg.words.length) {
    let wIdx = -1;
    for (let j = 0; j < seg.words.length; j++) {
      const w = seg.words[j];
      if (t >= (w.start ?? seg.start) && t <= (w.end ?? seg.end)) {
        wIdx = j;
        break;
      }
    }
    const newKey = wIdx >= 0 ? `${foundIdx}-${wIdx}` : "";
    if (newKey !== state.activeWordKey) {
      if (state.activeWordKey) {
        const oldChip = document.querySelector(`.word-chip[data-wkey="${state.activeWordKey}"]`);
        if (oldChip) oldChip.classList.remove("active-word");
      }
      state.activeWordKey = newKey;
      if (newKey) {
        const newChip = document.querySelector(`.word-chip[data-wkey="${newKey}"]`);
        if (newChip) newChip.classList.add("active-word");
      }
    }
  }
}

function renderLiveSubtitleOverlay(seg, t) {
  const karaoke = $("karaokeToggle").checked;
  const videoOverlay = $("videoSubtitleOverlay");
  const audioStage = $("audioSubtitleStage");

  if (!seg) {
    videoOverlay.classList.add("hidden");
    videoOverlay.innerHTML = "";
    if (state.segments.length) {
      audioStage.innerHTML = `<span class="subtitle-placeholder">...</span>`;
    }
    return;
  }

  let html = "";
  if (karaoke && seg.words && seg.words.length) {
    html = seg.words
      .map((w) => {
        const ws = w.start ?? seg.start;
        const we = w.end ?? seg.end;
        let cls = "karaoke-word";
        if (t >= ws && t <= we) cls += " current";
        else if (t > we) cls += " spoken";
        const suffix = /[a-zA-Z0-9]$/.test(w.word || "") ? " " : "";
        return `<span class="${cls}">${escapeHtml(w.word)}${suffix}</span>`;
      })
      .join("");
  } else {
    html = escapeHtml(seg.text);
  }

  if (state.media && state.media.media_type === "video") {
    videoOverlay.innerHTML = html;
    videoOverlay.classList.remove("hidden");
  } else {
    audioStage.innerHTML = html;
  }
}

function seekAndPlay(timeSec, segIdx = -1) {
  const el = getActiveMediaEl();
  if (!el) return;
  if (segIdx >= 0) {
    state.activeSegmentIdx = segIdx;
  }
  el.currentTime = Math.max(0, timeSec);
  el.play().catch(() => {});
}

/* ============================================================================
   Subtitle List Rendering, Inline Edit & Export
   ============================================================================ */
function renderSubtitleList() {
  const list = $("subtitleList");
  const query = $("subtitleSearch").value.trim().toLowerCase();
  const hasSegs = state.segments.length > 0;

  $("subtitleCountBadge").textContent = `${state.segments.length} 条`;
  $("exportSrtBtn").disabled = !hasSegs;
  $("exportVttBtn").disabled = !hasSegs;
  $("exportLrcBtn").disabled = !hasSegs;
  $("exportJsonBtn").disabled = !hasSegs;

  if (!hasSegs) {
    list.innerHTML = `
      <div class="subtitle-empty">
        <p>暂无对齐字幕</p>
        <span class="muted">在左侧上传音视频并点击「开始音文对齐」，对齐结果将显示在这里。</span>
      </div>
    `;
    return;
  }

  const filtered = state.segments
    .map((seg, idx) => ({ seg, idx }))
    .filter(({ seg }) => !query || seg.text.toLowerCase().includes(query));

  if (!filtered.length) {
    list.innerHTML = `<div class="subtitle-empty"><p>未找到匹配的字幕</p></div>`;
    return;
  }

  list.innerHTML = filtered
    .map(({ seg, idx }) => {
      const isEditing = state.editingSegId === seg.id;
      let contentHtml = "";
      if (isEditing) {
        contentHtml = `<input type="text" class="sub-edit-input" data-edit-idx="${idx}" value="${escapeHtml(seg.text)}" />`;
      } else if (seg.words && seg.words.length) {
        contentHtml = seg.words
          .map((w, wi) => {
            const wStart = w.start ?? seg.start;
            const suffix = /[a-zA-Z0-9]$/.test(w.word || "") ? " " : "";
            return `<span class="word-chip" data-wkey="${idx}-${wi}" data-wstart="${wStart}" title="${formatTimeShort(wStart)}">${escapeHtml(w.word)}${suffix}</span>`;
          })
          .join("");
      } else {
        contentHtml = escapeHtml(seg.text);
      }

      return `
        <div class="sub-item ${idx === state.activeSegmentIdx ? "active" : ""}" data-idx="${idx}">
          <div class="sub-item-head">
            <span class="sub-time-badge">${formatTimeShort(seg.start)} → ${formatTimeShort(seg.end)}</span>
            <div>
              <button type="button" class="btn btn-ghost btn-xs edit-sub-btn" data-idx="${idx}">${isEditing ? "保存" : "编辑"}</button>
              <span class="sub-idx">#${idx + 1}</span>
            </div>
          </div>
          <div class="sub-text-display">${contentHtml}</div>
        </div>
      `;
    })
    .join("");

  // Bind click-to-seek on segment & individual word chips
  list.querySelectorAll(".sub-item").forEach((item) => {
    const idx = Number(item.dataset.idx);
    item.addEventListener("click", (e) => {
      if (e.target.closest(".edit-sub-btn") || e.target.closest(".sub-edit-input")) return;
      const chip = e.target.closest(".word-chip");
      if (chip) {
        seekAndPlay(Number(chip.dataset.wstart), idx);
      } else {
        seekAndPlay(state.segments[idx].start, idx);
      }
    });
  });

  // Inline editing
  const saveInlineEdit = (idx) => {
    const seg = state.segments[idx];
    const input = list.querySelector(`.sub-edit-input[data-edit-idx="${idx}"]`);
    let changed = false;
    if (input && input.value.trim() && input.value.trim() !== seg.text) {
      seg.text = input.value.trim();
      seg.words = []; // clear word chips after manual text rewrite
      changed = true;
    }
    state.editingSegId = null;
    renderSubtitleList();
    if (changed) {
      persistSubtitleEdits();
    }
  };

  list.querySelectorAll(".edit-sub-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const idx = Number(btn.dataset.idx);
      const seg = state.segments[idx];
      if (state.editingSegId === seg.id) {
        saveInlineEdit(idx);
      } else {
        state.editingSegId = seg.id;
        renderSubtitleList();
        const input = list.querySelector(`.sub-edit-input[data-edit-idx="${idx}"]`);
        if (input) {
          input.focus();
          input.select();
        }
      }
    });
  });

  list.querySelectorAll(".sub-edit-input").forEach((input) => {
    input.addEventListener("keydown", (e) => {
      const idx = Number(input.dataset.editIdx);
      if (e.key === "Enter") {
        e.preventDefault();
        saveInlineEdit(idx);
      } else if (e.key === "Escape") {
        e.preventDefault();
        state.editingSegId = null;
        renderSubtitleList();
      }
    });
  });
}

async function persistSubtitleEdits() {
  if (!state.activeRecordId) return;
  try {
    const res = await fetch(`/api/history/${encodeURIComponent(state.activeRecordId)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ segments: state.segments }),
    });
    if (res.ok) {
      toast("字幕修改已同步保存到历史记录", "success");
    }
  } catch {
    // non-fatal
  }
}

function downloadFile(filename, content, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function getBaseFileName() {
  if (!state.media) return "aligned_subtitles";
  return state.media.filename.replace(/\.[^.]+$/, "");
}

function exportSubtitles(fmt) {
  if (!state.segments.length) return;
  const base = getBaseFileName();

  if (fmt === "srt") {
    const out = state.segments
      .map((s, i) => `${i + 1}\n${formatTimeSrt(s.start)} --> ${formatTimeSrt(s.end)}\n${s.text}\n`)
      .join("\n");
    downloadFile(`${base}.srt`, out);
  } else if (fmt === "vtt") {
    const out =
      "WEBVTT\n\n" +
      state.segments
        .map((s) => `${formatTimeVtt(s.start)} --> ${formatTimeVtt(s.end)}\n${s.text}\n`)
        .join("\n");
    downloadFile(`${base}.vtt`, out);
  } else if (fmt === "lrc") {
    const out = state.segments.map((s) => `[${formatTimeLrc(s.start)}]${s.text}`).join("\n");
    downloadFile(`${base}.lrc`, out);
  } else if (fmt === "json") {
    downloadFile(`${base}.aligned.json`, JSON.stringify({ segments: state.segments }, null, 2), "application/json");
  }
}

/* ============================================================================
   Work History & Cache Management
   ============================================================================ */
function openHistoryModal() {
  $("historyModal").classList.remove("hidden");
  fetchHistoryList();
}

function closeHistoryModal() {
  $("historyModal").classList.add("hidden");
}

async function fetchHistoryList() {
  const list = $("historyList");
  list.innerHTML = `<div class="subtitle-empty"><p>正在加载记录...</p></div>`;
  try {
    const res = await fetch("/api/history");
    const data = await res.json();
    const records = data.records || [];
    $("cacheSizeLabel").textContent = `缓存占用：${formatBytes(data.cache_bytes || 0)}（不含已下载模型）`;
    renderHistoryList(records);
  } catch (err) {
    list.innerHTML = `<div class="subtitle-empty"><p>加载记录失败</p></div>`;
  }
}

function renderHistoryList(records) {
  const list = $("historyList");
  if (!records.length) {
    list.innerHTML = `
      <div class="subtitle-empty">
        <p>暂无工作记录</p>
        <span class="muted">完成音文对齐后，记录会自动保存在这里，方便随时回看与继续编辑。</span>
      </div>
    `;
    return;
  }

  list.innerHTML = records
    .map((r) => {
      const preview = r.text_preview ? escapeHtml(r.text_preview) : "（自动语音识别对齐）";
      const durText = r.duration ? `${formatTimeShort(r.duration)}` : "--";
      return `
        <div class="history-item" data-id="${escapeHtml(r.id)}">
          <div class="history-item-main">
            <div class="history-item-top">
              <span class="type-pill">${r.media_type === "video" ? "VIDEO" : "AUDIO"}</span>
              <span class="history-filename" title="${escapeHtml(r.filename)}">${escapeHtml(r.filename || "未命名媒体")}</span>
              <span class="history-tag">${escapeHtml(r.model || "base")}</span>
            </div>
            <div class="history-meta">
              ${escapeHtml(r.created_at || "")} · ${r.segment_count || 0} 条字幕 · 时长 ${durText}
            </div>
            <div class="history-preview">${preview}</div>
          </div>
          <button type="button" class="btn btn-ghost btn-xs danger-text delete-history-btn" data-id="${escapeHtml(r.id)}">删除</button>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll(".history-item").forEach((item) => {
    item.addEventListener("click", (e) => {
      if (e.target.closest(".delete-history-btn")) return;
      loadHistoryRecord(item.dataset.id);
    });
  });

  list.querySelectorAll(".delete-history-btn").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteHistoryRecord(btn.dataset.id);
    });
  });
}

async function loadHistoryRecord(recordId) {
  const confirmed = window.confirm("加载该工作记录将替换当前页面的音视频、参考文本和对齐字幕，确定继续吗？");
  if (!confirmed) return;

  try {
    const res = await fetch(`/api/history/${encodeURIComponent(recordId)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "加载记录失败");

    const rec = data.record || {};
    const result = data.result || {};

    // Restore media if file still exists on disk
    if (data.media_exists) {
      const mediaObj = {
        media_id: rec.media_id,
        filename: rec.filename,
        size: rec.media_size || 0,
        media_type: rec.media_type || "audio",
        url: rec.media_url || `/api/media/${rec.media_id}`,
      };
      state.media = mediaObj;
      renderLoadedMedia(mediaObj);
    } else {
      clearMedia();
      toast("该记录对应的音视频缓存文件已不存在，仅恢复字幕与文本", "info");
    }

    // Restore reference text & model settings
    $("referenceText").value = data.reference_text || "";
    resetSplitUndo();
    updateTextStats();

    if (rec.model && state.models.some((m) => m.id === rec.model)) {
      state.selectedModel = rec.model;
      renderModelGrid();
    }
    if (rec.language) {
      const langSel = $("languageSelect");
      const hasOpt = Array.from(langSel.options).some((opt) => opt.value === rec.language);
      langSel.value = hasOpt ? rec.language : "auto";
    }
    if (rec.mode) $("modeSelect").value = rec.mode;
    if (typeof rec.max_chars === "number" || typeof rec.strip_trailing_punct === "boolean") {
      applySplitOptionsToUI(rec.max_chars, rec.strip_trailing_punct);
    }

    // Restore subtitles
    state.segments = result.segments || [];
    state.activeRecordId = recordId;
    state.activeSegmentIdx = -1;
    state.editingSegId = null;
    renderSubtitleList();

    closeHistoryModal();
    toast(`已加载工作记录：${rec.filename || recordId}`, "success");
  } catch (err) {
    toast(err.message, "error");
  }
}

async function deleteHistoryRecord(recordId) {
  try {
    const res = await fetch(`/api/history/${encodeURIComponent(recordId)}`, { method: "DELETE" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "删除失败");
    toast("已删除该条工作记录", "success");
    fetchHistoryList();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function clearAllCache() {
  const confirmed = window.confirm("确定要清空全部缓存吗？\n将删除所有历史工作记录、已上传的音视频及输出缓存文件（不会删除已下载的模型）。");
  if (!confirmed) return;

  try {
    const res = await fetch("/api/cache/clear", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "清空缓存失败");
    $("cacheSizeLabel").textContent = `缓存占用：${formatBytes(data.cache_bytes || 0)}（不含已下载模型）`;
    renderHistoryList([]);
    toast("已清空全部历史记录与缓存文件", "success");
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ============================================================================
   Event Wiring & Bootstrap
   ============================================================================ */
function setupDragAndDrop() {
  // Media drop zone
  const mediaZone = $("mediaDropZone");
  mediaZone.addEventListener("click", (e) => {
    if (e.target.closest("button")) return;
    $("mediaFileInput").click();
  });
  mediaZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    mediaZone.classList.add("drag-over");
  });
  mediaZone.addEventListener("dragleave", () => mediaZone.classList.remove("drag-over"));
  mediaZone.addEventListener("drop", (e) => {
    e.preventDefault();
    mediaZone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleMediaFile(file);
  });

  $("mediaFileInput").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleMediaFile(file);
  });
  $("replaceMediaBtn").addEventListener("click", () => $("mediaFileInput").click());
  $("clearMediaBtn").addEventListener("click", clearMedia);

  // Text drop zone
  const textWrap = $("textDropWrap");
  textWrap.addEventListener("dragover", (e) => {
    e.preventDefault();
    textWrap.classList.add("drag-over");
  });
  textWrap.addEventListener("dragleave", () => textWrap.classList.remove("drag-over"));
  textWrap.addEventListener("drop", (e) => {
    e.preventDefault();
    textWrap.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file) loadTextFile(file);
  });

  $("uploadTextBtn").addEventListener("click", () => $("textFileInput").click());
  $("textFileInput").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) loadTextFile(file);
    e.target.value = "";
  });

  $("pasteTextBtn").addEventListener("click", async () => {
    try {
      const txt = await navigator.clipboard.readText();
      if (txt) {
        $("referenceText").value = txt;
        resetSplitUndo();
        updateTextStats();
        toast("已从剪贴板粘贴文本", "success");
      }
    } catch {
      toast("浏览器未授予剪贴板权限，请直接使用 Ctrl+V 粘贴", "info");
      $("referenceText").focus();
    }
  });

  $("clearTextBtn").addEventListener("click", () => {
    $("referenceText").value = "";
    resetSplitUndo();
    updateTextStats();
  });

  $("referenceText").addEventListener("input", updateTextStats);

  $("splitPresetSelect").addEventListener("change", () => {
    syncSplitPresetUI();
    saveSplitSettings();
  });
  $("customMaxCharsInput").addEventListener("change", saveSplitSettings);
  $("stripPunctToggle").addEventListener("change", saveSplitSettings);
  $("smartSplitBtn").addEventListener("click", smartSplitReferenceText);
  $("undoSplitBtn").addEventListener("click", undoSmartSplit);
}

function setupControls() {
  $("themeToggleBtn").addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  });

  $("openHistoryBtn").addEventListener("click", openHistoryModal);
  $("closeHistoryModalBtn").addEventListener("click", closeHistoryModal);
  $("historyModal").addEventListener("click", (e) => {
    if (e.target === $("historyModal")) closeHistoryModal();
  });
  $("clearCacheBtn").addEventListener("click", clearAllCache);

  $("envStatusBtn").addEventListener("click", openInstallModal);
  $("bannerInstallBtn").addEventListener("click", openInstallModal);
  $("closeInstallModalBtn").addEventListener("click", closeInstallModal);
  $("installModal").addEventListener("click", (e) => {
    if (e.target === $("installModal")) closeInstallModal();
  });
  $("runInstallBtn").addEventListener("click", startOneClickInstall);

  $("refreshModelsBtn").addEventListener("click", fetchModels);
  $("downloadModelBtn").addEventListener("click", downloadSelectedModel);
  $("startAlignBtn").addEventListener("click", startAlignment);
  $("cancelJobBtn").addEventListener("click", cancelActiveJob);

  // Playback transport
  bindMediaElementEvents($("videoPlayer"));
  bindMediaElementEvents($("audioPlayer"));

  $("playPauseBtn").addEventListener("click", () => {
    const el = getActiveMediaEl();
    if (!el) return;
    if (el.paused) el.play().catch(() => {});
    else el.pause();
  });

  $("skipBackBtn").addEventListener("click", () => {
    const el = getActiveMediaEl();
    if (el) el.currentTime = Math.max(0, el.currentTime - 3);
  });

  $("skipFwdBtn").addEventListener("click", () => {
    const el = getActiveMediaEl();
    if (el) el.currentTime = Math.min(el.duration || 0, el.currentTime + 3);
  });

  $("seekSlider").addEventListener("input", (e) => {
    const el = getActiveMediaEl();
    if (el) el.currentTime = Number(e.target.value);
  });

  $("speedSelect").addEventListener("change", (e) => {
    const rate = Number(e.target.value);
    $("videoPlayer").playbackRate = rate;
    $("audioPlayer").playbackRate = rate;
  });

  $("subtitleSearch").addEventListener("input", renderSubtitleList);
  $("exportSrtBtn").addEventListener("click", () => exportSubtitles("srt"));
  $("exportVttBtn").addEventListener("click", () => exportSubtitles("vtt"));
  $("exportLrcBtn").addEventListener("click", () => exportSubtitles("lrc"));
  $("exportJsonBtn").addEventListener("click", () => exportSubtitles("json"));
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initSplitSettings();
  setupDragAndDrop();
  setupControls();
  updateTextStats();
  fetchEnvStatus();
  fetchModels();
});
