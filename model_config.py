"""Shared configuration for WhisperX Audio-Text Alignment Studio."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ALIGN_MODEL_DIR = MODELS_DIR / "align"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
WEB_DIR = BASE_DIR / "web"
VENV_DIR = BASE_DIR / ".venv"

MODEL_TIERS = [
    {
        "id": "tiny",
        "name": "Tiny",
        "size_hint": "~75 MB",
        "vram_hint": "~1 GB",
        "speed": "极快",
        "accuracy": "基础",
        "desc": "体积最小、速度最快，适合快速预览与低配 CPU",
    },
    {
        "id": "base",
        "name": "Base",
        "size_hint": "~145 MB",
        "vram_hint": "~1 GB",
        "speed": "很快",
        "accuracy": "良好",
        "desc": "速度与精度均衡，日常 CPU 音文对齐推荐",
    },
    {
        "id": "small",
        "name": "Small",
        "size_hint": "~480 MB",
        "vram_hint": "~2 GB",
        "speed": "中等",
        "accuracy": "较高",
        "desc": "中英文识别与锚点定位更准确，性价比高",
    },
    {
        "id": "medium",
        "name": "Medium",
        "size_hint": "~1.5 GB",
        "vram_hint": "~5 GB",
        "speed": "较慢",
        "accuracy": "高",
        "desc": "复杂口音、长音频及专业文本对齐表现优秀",
    },
    {
        "id": "large-v2",
        "name": "Large-v2",
        "size_hint": "~3.1 GB",
        "vram_hint": "~8 GB",
        "speed": "慢",
        "accuracy": "极高",
        "desc": "经典大模型，多语种与嘈杂环境高鲁棒性",
    },
    {
        "id": "large-v3",
        "name": "Large-v3",
        "size_hint": "~3.1 GB",
        "vram_hint": "~8 GB",
        "speed": "慢",
        "accuracy": "最高",
        "desc": "最高精度旗舰模型，推荐 GPU 环境使用",
    },
    {
        "id": "large-v3-turbo",
        "name": "Large-v3-Turbo",
        "size_hint": "~1.6 GB",
        "vram_hint": "~6 GB",
        "speed": "较快",
        "accuracy": "极高",
        "desc": "兼顾 Large-v3 精度与更快推理速度",
    },
]

MODEL_TIER_IDS = {m["id"] for m in MODEL_TIERS}

# Domestic China mirror (ModelScope / 魔搭社区) CTranslate2 repos for faster-whisper / WhisperX
MODELSCOPE_WHISPER_REPOS = {
    "tiny": "pengzhendong/faster-whisper-tiny",
    "base": "pengzhendong/faster-whisper-base",
    "small": "pengzhendong/faster-whisper-small",
    "medium": "pengzhendong/faster-whisper-medium",
    "large-v2": "pengzhendong/faster-whisper-large-v2",
    "large-v3": "pengzhendong/faster-whisper-large-v3",
    "large-v3-turbo": "pengzhendong/faster-whisper-large-v3-turbo",
}

# Domestic ModelScope repos for WhisperX wav2vec2 forced alignment models
MODELSCOPE_ALIGN_REPOS = {
    "zh": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
    "ja": "jonatasgrosman/wav2vec2-large-xlsr-53-japanese",
    "fr": "jonatasgrosman/wav2vec2-large-xlsr-53-french",
    "de": "jonatasgrosman/wav2vec2-large-xlsr-53-german",
    "es": "jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
    "ru": "jonatasgrosman/wav2vec2-large-xlsr-53-russian",
}

SUPPORTED_LANGUAGES = [
    {"code": "auto", "label": "自动检测 (Auto)"},
    {"code": "zh", "label": "中文 (zh)"},
    {"code": "en", "label": "English (en)"},
    {"code": "ja", "label": "日本語 (ja)"},
    {"code": "ko", "label": "한국어 (ko)"},
    {"code": "fr", "label": "Français (fr)"},
    {"code": "de", "label": "Deutsch (de)"},
    {"code": "es", "label": "Español (es)"},
    {"code": "ru", "label": "Русский (ru)"},
]


def ensure_directories() -> None:
    """Create workspace and per-model-tier directories."""
    for d in (MODELS_DIR, ALIGN_MODEL_DIR, UPLOADS_DIR, OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for m in MODEL_TIERS:
        (MODELS_DIR / m["id"]).mkdir(parents=True, exist_ok=True)


def get_model_dir(model_id: str) -> Path:
    if model_id not in MODEL_TIER_IDS:
        raise ValueError(f"Unsupported model tier: {model_id}")
    path = MODELS_DIR / model_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_local_whisper_model_dir(model_id: str) -> Path | None:
    """Return the local directory containing model.bin if already downloaded."""
    model_dir = get_model_dir(model_id)
    if (model_dir / "model.bin").is_file() and (model_dir / "model.bin").stat().st_size > 1_000_000:
        return model_dir
    for p in model_dir.rglob("model.bin"):
        if p.is_file() and p.stat().st_size > 1_000_000:
            return p.parent
    return None


def inspect_model_dir(model_id: str) -> dict:
    """Check whether a model tier directory contains downloaded model weights."""
    model_dir = get_model_dir(model_id)
    total_bytes = 0
    has_weights = False
    for p in model_dir.rglob("*"):
        if p.is_file() and not p.name.endswith(".part"):
            size = p.stat().st_size
            total_bytes += size
            # faster-whisper / CTranslate2 weights are stored as model.bin
            if p.name == "model.bin" or (p.suffix in {".bin", ".safetensors", ".pt"} and size > 1_000_000):
                has_weights = True
    return {
        "dir": str(model_dir),
        "installed": has_weights,
        "size_bytes": total_bytes,
    }


def inspect_align_models() -> dict:
    """Inspect installed wav2vec2 phoneme alignment models under models/align/."""
    ALIGN_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    installed_langs: list[dict] = []
    for lang in MODELSCOPE_ALIGN_REPOS:
        lang_dir = ALIGN_MODEL_DIR / lang
        if not lang_dir.is_dir():
            continue
        total_bytes = 0
        has_weights = False
        for p in lang_dir.rglob("*"):
            if p.is_file() and not p.name.endswith(".part"):
                size = p.stat().st_size
                total_bytes += size
                if p.suffix in {".bin", ".safetensors", ".pt"} and size > 1_000_000:
                    has_weights = True
        if has_weights:
            installed_langs.append({"lang": lang, "dir": str(lang_dir), "size_bytes": total_bytes})

    zh_installed = any(item["lang"] == "zh" for item in installed_langs)
    return {
        "dir": str(ALIGN_MODEL_DIR),
        "installed": len(installed_langs) > 0,
        "zh_installed": zh_installed,
        "languages": installed_langs,
    }
