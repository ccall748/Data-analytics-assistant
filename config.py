"""
AI 数据分析助手 - 全局配置

本地部署读取 .env 文件，云端部署由 app.py 在启动时将 st.secrets 注入 os.environ。
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).parent
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


# ── LLM 配置 ──────────────────────────────────────────
MODEL_PROVIDER = _env("MODEL_PROVIDER", "openai").lower()
ANTHROPIC_API_KEY = _env("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = _env("OPENAI_API_KEY", "")

ANTHROPIC_MODEL = _env("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
OPENAI_MODEL = _env("OPENAI_MODEL", "gpt-4o")
OPENAI_BASE_URL = _env("OPENAI_BASE_URL", "")

# ── 访问控制 ──────────────────────────────────────────
ACCESS_PASSWORD = _env("ACCESS_PASSWORD", "")

# ── 文件上传配置 ──────────────────────────────────────
MAX_FILE_SIZE_MB = int(_env("MAX_FILE_SIZE_MB", "200"))
MAX_PREVIEW_ROWS = 100
MAX_PROFILE_ROWS = 50000
CHUNK_SIZE = 10000

# ── 代码执行配置 ──────────────────────────────────────
CODE_TIMEOUT_SECONDS = int(_env("CODE_TIMEOUT_SECONDS", "30"))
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
    "#4F3CC5", "#10987A", "#D97706", "#4B8BBE",
    "#E0557A", "#8B6F47", "#6C8EBF", "#82B366",
    "#B85450", "#9673A6",
]

# ── 数据体检配置 ──────────────────────────────────────
# 上传数据后自动运行的本地分析引擎参数
HEALTH_CHECK = {
    "outlier_method": "iqr",         # iqr | zscore
    "outlier_threshold": 1.5,        # IQR 倍数（>1.5 为异常，>3.0 为极端异常）
    "correlation_threshold": 0.7,    # 高相关阈值（|r| > 此值被标记）
    "missing_high_threshold": 0.3,   # 高缺失率阈值（>30% 列为严重缺失）
    "imbalance_threshold": 0.8,      # 类别失衡阈值（最大类占比 >80%）
    "skewness_threshold": 1.0,       # 偏度阈值（|skew| > 1.0 标记为偏态）
    "max_outlier_columns": 20,       # 异常值检测最多分析的列数（保护大宽表性能）
    "max_correlation_pairs": 10,     # 高相关对最多返回数
}

# ── 报告配置 ──────────────────────────────────────────
REPORT_TEMPLATE_DIR = ROOT_DIR / "templates"
REPORT_TEMPLATE = REPORT_TEMPLATE_DIR / "report_template.html"
