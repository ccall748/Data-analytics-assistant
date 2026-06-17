"""
AI 数据分析助手 - 全局配置
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# 项目根目录
ROOT_DIR = Path(__file__).parent
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── LLM 配置 ──────────────────────────────────────────
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "anthropic").lower()  # "anthropic" | "openai"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# 模型默认值
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")  # 自定义 API 地址（如 DeepSeek: https://api.deepseek.com）

# ── 文件上传配置 ──────────────────────────────────────
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "200"))
MAX_PREVIEW_ROWS = 100       # 数据预览最大行数
MAX_PROFILE_ROWS = 50000     # 数据概况分析采样行数（大文件分块处理）
CHUNK_SIZE = 10000           # 大文件分块读取大小

# ── 代码执行配置 ──────────────────────────────────────
CODE_TIMEOUT_SECONDS = int(os.getenv("CODE_TIMEOUT_SECONDS", "30"))
MAX_OUTPUT_LENGTH = 5000     # print 输出最大字符数

# 允许导入的模块白名单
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

# 危险代码模式（黑名单关键字/模式）
DANGEROUS_PATTERNS = [
    "os.system", "os.popen", "os.remove", "os.unlink", "os.rmdir",
    "subprocess", "shutil.rmtree", "shutil.remove",
    "eval(", "exec(", "compile(", "__import__(",
    "open(",  # 文件写入风险
    "requests.", "urllib.", "socket.",
    "sys.exit", "sys.path",
    "breakpoint(",
]

# ── 图表配置 ──────────────────────────────────────────
# 中文字体优先级
CHINESE_FONT_CANDIDATES = [
    "Microsoft YaHei",   # Windows 11 中文版默认
    "SimHei",
    "DengXian",
    "FangSong",
    "KaiTi",
    "SimSun",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "Source Han Sans SC",
]

# 图表默认配色
CHART_COLORS = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2",
    "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7",
    "#9C755F", "#BAB0AC",
]

# ── 报告配置 ──────────────────────────────────────────
REPORT_TEMPLATE_DIR = ROOT_DIR / "templates"
REPORT_TEMPLATE = REPORT_TEMPLATE_DIR / "report_template.html"
