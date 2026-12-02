# WhisperX Studio · 音文对齐工作台

基于 **WhisperX** 的本地音文强制对齐工具，支持 MP3 / MP4 音视频与文本的词级精准对齐、模型分目录独立管理、国内魔搭社区满速下载与断点续传、一键安装运行环境与对齐模型、深浅色双主题切换、历史工作记录回溯，以及内置播放器实时字幕验证与导出。

## 核心功能

- **多种输入方式**
  - **音视频**：支持拖拽或点击上传 `MP3`、`MP4`（同时兼容 `WAV`、`M4A`、`FLAC`、`OGG`、`WEBM` 等）。
  - **文本**：支持拖拽 `.txt` / `.srt` / `.vtt` / `.lrc` / `.md`、点击上传文件、一键粘贴剪贴板或直接编辑，并自动清洗旧字幕时间戳；文本留空时自动执行 WhisperX 语音识别并词级对齐。
- **不同等级模型独立建目录 + 国内镜像高速下载**
  - 每个模型等级均存放在独立子目录中，互不干扰：
    - `models/tiny/`、`models/base/`、`models/small/`、`models/medium/`、`models/large-v2/`、`models/large-v3/`、`models/large-v3-turbo/`
    - `models/align/`（WhisperX 音素级 wav2vec2 对齐模型，按语种分目录存储）
  - 默认内置 **阿里云魔搭社区（ModelScope）国内直连镜像**，支持大文件校验与 HTTP `Range` 自动断点续传，并自动跳过无用的跨框架权重文件；同时支持切换 `HF-Mirror` 或 `HuggingFace` 官方源。
  - 执行对齐时，若所选模型尚未安装，将自动下载至对应目录；下载完成后本地离线复用。
- **真正免装 Python + 一键安装 WhisperX 运行环境与对齐模型**
  - **Windows 免装 Python**：首次双击 `start.bat` 或 `install_env.bat` 时，若本地尚无独立运行时，将自动从国内镜像（阿里云 `npmmirror` / 官方 PSF 便携包）下载独立便携版 **Python 3.12** 至 `.runtime/python/`，**无需手动安装系统 Python**，也不会受系统 Python 版本过高/过低或微软商店空壳别名影响。
  - 服务端 `server.py` 基于 Python 标准库实现，**零第三方依赖即可直接启动**。
  - 点击页面顶部环境状态按钮即可在独立虚拟环境（`.venv`）中一键安装 PyTorch（自动检测 NVIDIA CUDA 12.6 / CPU）、WhisperX、离线 NLTK 分词数据（`models/nltk_data/`）及对应语种的音素对齐模型；也可直接运行 `install_env.bat`。
- **无窗口静默启停**
  - 双击 `start.bat` 无黑框后台启动服务并自动打开浏览器；双击 `stop.bat` 静默结束后台服务及其子任务。
- **深色 / 浅色双主题模式**
  - 顶部导航栏一键切换深色 / 浅色模式，自动记忆用户偏好。
- **播放验证、字幕编辑与导出**
  - 内置 MP4 视频播放器（底部实时叠加字幕）与 MP3 音频舞台（动态频谱 + 卡拉 OK 式**词级高亮**）。
  - 点击任意字幕句或单个词语即可跳转播放验证，支持单句循环、0.5x–2.0x 倍速、在线编辑（自动持久化到历史记录）。
  - 一键导出 **SRT / VTT / LRC / JSON（含词级时间戳）**。
- **工作记录与缓存管理**
  - 顶部「**记录**」按钮可查看历史对齐记录，点击即可确认并恢复当时的音视频、文本与对齐字幕；支持单条删除或一键清空全部缓存（不删除已下载模型）。

## 环境要求

- **操作系统**：Windows 10 / 11（推荐，内置免装 Python 引导与 `.bat` 静默启停脚本；Linux / macOS 可使用 Python 3.10–3.12 直接运行 `python server.py`）
- **Python**：Windows **无需提前安装**（首次启动自动下载独立便携版 Python 3.12 到 `.runtime/python/`）；Linux / macOS 需 Python 3.10 – 3.12
- **FFmpeg**：需已安装并加入系统 `PATH`（Windows 可在终端执行一行命令快速安装：`winget install Gyan.FFmpeg`）

## 快速开始

1. **启动工作台**（Windows 无需提前安装 Python 或任何依赖）：
   - Windows 直接双击 `start.bat`（首次自动下载 ~30 MB 便携版 Python 3.12，后续无黑框静默秒开），或手动运行：
     ```bash
     python server.py
     ```
   - 浏览器将自动打开 `http://127.0.0.1:8765`。
2. **一键安装运行环境与对齐模型**（首次使用）：
   - 在页面顶部点击环境状态胶囊 →「**一键安装环境与对齐模型**」，或直接运行 `install_env.bat`。
3. **开始音文对齐**：
   - 拖入 MP3 / MP4，粘贴或拖入文本，选择模型等级（如 `base` / `small`），点击「**开始音文对齐**」即可。
4. **停止服务**：
   - 双击 `stop.bat` 即可静默停止后台服务。

## 目录结构

```text
├── server.py            # 零依赖 HTTP 后端（环境管理 / SSE 进度 / 流媒体 / 历史记录）
├── align_worker.py      # WhisperX 强制音文对齐、魔搭断点续传与离线分词引擎
├── model_config.py      # 模型等级、独立目录与镜像白名单配置
├── bootstrap_python.ps1 # Windows 免装 Python 3.12 便携运行时自动引导脚本
├── web/                 # 前端界面（HTML / CSS / JS，深浅色双主题）
├── .runtime/            # 自动下载的独立便携版 Python 3.12（Git 已忽略）
├── models/              # 自动下载的模型与分词数据目录（Git 已忽略权重文件）
│   ├── tiny/ base/ small/ medium/ large-v2/ large-v3/ large-v3-turbo/
│   ├── align/
│   └── nltk_data/
├── uploads/             # 上传的音视频缓存（Git 已忽略）
├── outputs/             # 对齐结果与历史记录缓存（Git 已忽略）
├── start.bat            # Windows 免装 Python 无窗口启动脚本
├── stop.bat             # Windows 无窗口停止脚本
└── install_env.bat      # Windows 免装 Python 一键安装脚本
```

## License

[MIT](LICENSE)
