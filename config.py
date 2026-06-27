"""
AI 数据分析助手 - 全局配置

同时支持本地部署（.env 文件）和 Streamlit Cloud 部署（st.secrets）。
优先级：st.secrets > .env 文件 > 默认值
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件（本地部署时使用，云端部署时 st.secrets 优先）
load_dotenv()

# 项目根目录
ROOT_DIR = Path(__file__).parent
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def _config(key: str, default: str = "") -> str:
    """
    统一配置读取：先读 Streamlit Cloud secrets，再读 .env，最后用默认值。
    """
    try:
        import streamlit as st
        val = st.secrets.get(key, "")
        if val:
            return val
    except Exception:
        pass
    return os.getenv(key, default)


# ── LLM 配置 ──────────────────────────────────────────
MODEL_PROVIDER = _config("MODEL_PROVIDER", "openai").lower()
ANTHROPIC_API_KEY = _config("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = _config("OPENAI_API_KEY", "")

ANTHROPIC_MODEL = _config("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
OPENAI_MODEL = _config("OPENAI_MODEL", "gpt-4o")
OPENAI_BASE_URL = _config("OPENAI_BASE_URL", "")

# ── 访问控制 ──────────────────────────────────────────
ACCESS_PASSWORD = _config("ACCESS_PASSWORD", "")  # 为空则不启用密码

# ── 文件上传配置 ──────────────────────────────────────
MAX_FILE_SIZE_MB = int(_config("MAX_FILE_SIZE_MB", "200"))
MAX_PREVIEW_ROWS = 100
MAX_PROFILE_ROWS = 50000
CHUNK_SIZE = 10000

# ── 代码执行配置 ──────────────────────────────────────
CODE_TIMEOUT_SECONDS = int(_config("CODE_TIMEOUT_SECONDS", "30"))
MAX_OUTPUT_LENGTH = 5000

ALLOWED_IMPORTS = {
    "pandas", "numpy", "matplotlib", "matplotlib.pyplot",
    "plotly", "plotly.express", "plotly.graph_objects",
    "seaborn", "scipy", "scipy.stats", "scipy.optimize",
    "sklearn", "sklearn.preprocessing", "sklearn.cluster",
    "sklearn.decomposition", "sklearn.linear_model",
    "math", "statistics", "collections", "itertools",
    "datetime", "json", "re", "warnings", "typing",
    "functools", "operator",
}

DANGEROUS_PATTERNS = [
    "os.system", "os.popen", "os.remove", "os.unlink", "os.rmdir",
    "subprocess", "shutil.rmtree", "shutil.remove",
    "eval(", "exec(", "compile(", "__import__(",
    "open(",
    "requests.", "urllib.", "socket.",
    "sys.exit", "sys.path",
    "breakpoint(",
]

# ── 图表配置 ──────────────────────────────────────────
CHINESE_FONT_CANDIDATES = [
    "Microsoft YaHei", "SimHei", "DengXian", "FangSong",
    "KaiTi", "SimSun", "Noto Sans CJK SC",
    "WenQuanYi Micro Hei", "Source Han Sans SC",
]

CHART_COLORS = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2",
    "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7",
    "#9C755F", "#BAB0AC",
]

# ── 报告配置 ──────────────────────────────────────────
REPORT_TEMPLATE_DIR = ROOT_DIR / "templates"
REPORT_TEMPLATE = REPORT_TEMPLATE_DIR / "report_template.html"
