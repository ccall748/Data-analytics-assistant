"""
AI 数据分析助手 — 主程序入口

基于 Streamlit 构建的 Web 界面，整合所有模块：
- CSV 上传与数据预览
- 自然语言对话分析
- 可视化图表自动生成
- 一键导出分析报告
"""
import sys, os, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

# ── 页面配置必须在最前面 ───────────────────────────────
st.set_page_config(
    page_title="AI 数据分析助手",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 将 Streamlit Cloud Secrets 注入环境变量 ────────────
# 这样后续导入的 config.py 就能通过 os.getenv 读到云端配置
try:
    for key, value in st.secrets.items():
        os.environ[key] = str(value)
except Exception:
    pass  # 本地运行没有 secrets 正常

# ── 延迟导入（确保 secrets 已注入） ─────────────────────
import pandas as pd
from config import MAX_FILE_SIZE_MB, ACCESS_PASSWORD
from modules.data_loader import load_csv, load_excel, profile_dataframe, clean_column_names, suggest_join_keys, profile_multi_dataframe
from modules.llm_agent import (
    get_llm_provider,
    extract_code_from_response,
    build_conversation_messages,
)
from modules.code_executor import execute_code
from modules.visualization import setup_chinese_font
from modules.report_generator import (
    generate_html_report,
    generate_markdown_report,
    save_report,
)
from modules.insight_engine import run_health_check, run_multi_health_check
from prompts.system_prompt import build_system_prompt, build_insight_story_prompt

# ── 自定义 CSS（精密仪器 · Precision Lens） ─────────────────
def inject_custom_css():
    st.markdown("""
    <style>
    /* ═══════════════════════════════════════════════════════
       Precision Lens — 精密仪器设计系统
       签名元素：同心圆透镜品牌标记 ◎
       用色克制：全界面仅有 indigo-violet 一个强调色
       ═══════════════════════════════════════════════════════ */

    /* ── Design Tokens ─────────────────────────────── */
    :root {
      --bg: #EEF0F2;
      --surface: #FFFFFF;
      --text: #18191E;
      --text-secondary: #5F6169;
      --text-muted: #91939B;
      --border: #DCDBD9;
      --accent: #4F3CC5;
      --accent-soft: #EBE9F9;
      --accent-hover: #3E2FA8;
      --positive: #10987A;
      --warning: #D97706;
      --radius: 5px;
      --radius-sm: 3px;
      --font-serif: 'Songti SC', 'STSong', 'Noto Serif CJK SC', 'SimSun', serif;
      --font-sans: 'PingFang SC', 'Microsoft YaHei', 'Hiragino Sans GB', system-ui, -apple-system, sans-serif;
      --font-mono: 'SF Mono', 'Cascadia Code', 'Consolas', 'Menlo', monospace;
      --shadow-sm: 0 1px 2px rgba(0,0,0,0.04);
      --shadow-md: 0 4px 16px rgba(0,0,0,0.06);
      --transition: 0.2s cubic-bezier(0.2, 0, 0, 1);
    }

    /* ── Global ─────────────────────────────────────── */
    .stApp {
      background: var(--bg);
      font-family: var(--font-sans);
      color: var(--text);
      -webkit-font-smoothing: antialiased;
    }

    /* ── Sidebar ────────────────────────────────────── */
    [data-testid="stSidebar"] {
      background: var(--surface);
      border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] .stMarkdown h1 {
      font-family: var(--font-serif);
      font-size: 1.15rem !important;
      font-weight: 600;
      letter-spacing: 0.02em;
    }
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
      font-family: var(--font-sans);
      font-size: 0.72rem !important;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: var(--text-muted) !important;
    }
    [data-testid="stSidebar"] .stSelectbox > div > div {
      border: 1px solid var(--border);
      border-radius: var(--radius);
    }

    /* ── Brand Mark — 签名：同心圆透镜 ◎ ──────────── */
    .brand-mark {
      width: 38px; height: 38px;
      border-radius: 50%;
      border: 2.5px solid var(--accent);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
      vertical-align: middle;
      margin-right: 10px;
      position: relative;
    }
    .brand-mark::after {
      content: '';
      width: 8px; height: 8px;
      border-radius: 50%;
      background: var(--accent);
    }
    .brand-name {
      display: inline-block;
      vertical-align: middle;
      font-family: var(--font-serif);
      font-size: 1.05rem;
      font-weight: 600;
      letter-spacing: 0.02em;
      color: var(--text);
      line-height: 1.3;
    }
    .brand-sub {
      font-size: 0.7rem;
      color: var(--text-muted);
      letter-spacing: 0.03em;
      font-weight: 400;
    }

    /* ── Tabs — 精确的下划线指示器 ────────────────── */
    .stTabs [data-baseweb="tab-list"] {
      gap: 0;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
      border-radius: 0 !important;
      border-bottom: 2.5px solid transparent;
      color: var(--text-secondary);
      font-weight: 500;
      font-size: 0.88rem;
      padding: 10px 22px;
      transition: color var(--transition), border-color var(--transition);
      font-family: var(--font-sans);
      letter-spacing: 0.01em;
    }
    .stTabs [data-baseweb="tab"]:hover {
      color: var(--text);
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
      color: var(--accent) !important;
      border-bottom-color: var(--accent) !important;
      font-weight: 600;
    }

    /* ── Stat Cards — 克制的高亮 ──────────────────── */
    [data-testid="stMetric"] {
      background: var(--surface);
      padding: 20px 20px;
      border-radius: var(--radius);
      border: 1px solid var(--border);
      box-shadow: var(--shadow-sm);
      transition: transform var(--transition), box-shadow var(--transition);
    }
    [data-testid="stMetric"]:hover {
      transform: translateY(-3px);
      box-shadow: var(--shadow-md);
      border-color: var(--accent-soft);
    }
    [data-testid="stMetricLabel"] {
      font-size: 0.64rem !important;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: var(--text-muted) !important;
      font-weight: 500;
    }
    [data-testid="stMetricValue"] {
      font-family: var(--font-serif) !important;
      font-size: 1.75rem !important;
      font-weight: 700 !important;
      color: var(--text) !important;
      line-height: 1.15 !important;
      margin-top: 2px;
    }
    [data-testid="stMetricDelta"] {
      color: var(--positive) !important;
      font-weight: 500;
    }

    /* ── Data Tables — 精确的排版网格 ─────────────── */
    .stDataFrame {
      border-radius: var(--radius);
      overflow: hidden;
      border: 1px solid var(--border);
    }
    .stDataFrame thead th {
      font-size: 0.66rem !important;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-muted) !important;
      background: #FAFAF9;
      border-bottom: 2px solid var(--border) !important;
      font-weight: 600;
      padding: 10px 14px !important;
    }
    .stDataFrame tbody td {
      font-size: 0.85rem;
      font-variant-numeric: tabular-nums;
    }
    .stDataFrame tbody tr:hover td {
      background: #F6F6F9;
    }

    /* ── Chat Messages ─────────────────────────────── */
    [data-testid="stChatMessage"] {
      border-radius: var(--radius) !important;
      line-height: 1.65;
      font-size: 0.9rem;
    }
    [data-testid="stChatMessage"][data-testid="user-message"] {
      background: var(--text) !important;
      color: #FFFFFF !important;
    }
    [data-testid="stChatMessage"][data-testid="assistant-message"] {
      background: var(--surface) !important;
      border: 1px solid var(--border) !important;
      border-left: 3px solid var(--accent) !important;
    }
    [data-testid="stChatInput"] textarea {
      border: 1px solid var(--border) !important;
      border-radius: var(--radius) !important;
      font-family: var(--font-sans);
      transition: border-color var(--transition), box-shadow var(--transition);
    }
    [data-testid="stChatInput"] textarea:focus {
      border-color: var(--accent) !important;
      box-shadow: 0 0 0 3px rgba(79,60,197,0.1) !important;
    }

    /* ── Buttons — 仅主按钮用强调色 ───────────────── */
    .stButton > button {
      border-radius: var(--radius) !important;
      background: var(--accent) !important;
      color: #fff !important;
      border: none !important;
      font-weight: 600;
      font-size: 0.84rem;
      letter-spacing: 0.02em;
      padding: 10px 22px;
      transition: background var(--transition), transform var(--transition);
      font-family: var(--font-sans);
    }
    .stButton > button:hover {
      background: var(--accent-hover) !important;
      transform: translateY(-1px);
    }
    .stButton > button[kind="secondary"] {
      background: transparent !important;
      color: var(--text-secondary) !important;
      border: 1px solid var(--border) !important;
    }
    .stButton > button[kind="secondary"]:hover {
      background: var(--accent-soft) !important;
      color: var(--accent) !important;
      border-color: var(--accent-soft) !important;
    }

    /* ── File Uploader ─────────────────────────────── */
    [data-testid="stFileUploader"] section {
      border: 2px dashed var(--border) !important;
      border-radius: var(--radius) !important;
      padding: 24px 16px;
      transition: border-color var(--transition), background var(--transition);
    }
    [data-testid="stFileUploader"] section:hover {
      border-color: var(--accent) !important;
      background: var(--accent-soft);
    }

    /* ── Code Blocks — 左侧强调色条 ──────────────── */
    .stCodeBlock {
      border-radius: var(--radius) !important;
      border-left: 3px solid var(--accent) !important;
      font-family: var(--font-mono);
      font-size: 0.82rem;
    }

    /* ── Alerts — 语义色左边条 ───────────────────── */
    .stAlert {
      border-radius: var(--radius) !important;
      border-left: 3px solid var(--accent) !important;
      font-size: 0.88rem;
    }
    div[data-testid="stAlert"] [kind="info"] {
      border-left-color: var(--accent) !important;
    }
    div[data-testid="stAlert"] [kind="success"] {
      border-left-color: var(--positive) !important;
    }
    div[data-testid="stAlert"] [kind="warning"] {
      border-left-color: var(--warning) !important;
    }

    /* ── Expander ──────────────────────────────────── */
    [data-testid="stExpander"] summary {
      font-weight: 600;
      color: var(--text-secondary);
      font-size: 0.85rem;
      border-radius: var(--radius);
    }
    [data-testid="stExpander"] summary:hover {
      color: var(--text);
    }

    /* ── Spinner ───────────────────────────────────── */
    .stSpinner > div {
      border-top-color: var(--accent) !important;
    }

    /* ── General Typography ────────────────────────── */
    h1, h2, h3 {
      font-family: var(--font-serif);
      color: var(--text);
    }
    h1 { font-size: 1.5rem; font-weight: 700; letter-spacing: 0.02em; }
    h2 { font-size: 1.2rem; font-weight: 600; letter-spacing: 0.01em; }
    h3 { font-size: 1rem; font-weight: 600; }
    a {
      color: var(--accent);
      text-decoration: none;
      transition: color var(--transition);
    }
    a:hover { color: var(--accent-hover); text-decoration: underline; }
    code {
      font-family: var(--font-mono);
      font-size: 0.85em;
    }
    hr { border-color: var(--border); }

    /* ── Selectbox ─────────────────────────────────── */
    .stSelectbox [data-baseweb="select"] > div {
      border-radius: var(--radius);
      border-color: var(--border);
    }

    /* ── Text Inputs ───────────────────────────────── */
    .stTextInput > div > div > input {
      border-radius: var(--radius);
      border: 1px solid var(--border);
      font-family: var(--font-sans);
    }
    .stTextInput > div > div > input:focus {
      border-color: var(--accent);
    }

    /* ── Focus states — 可见键盘焦点 ─────────────── */
    *:focus-visible {
      outline: 2px solid var(--accent) !important;
      outline-offset: 2px;
    }

    /* ── Reduced motion — 尊重用户偏好 ───────────── */
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
      }
    }

    /* ── Responsive ────────────────────────────────── */
    @media (max-width: 860px) {
      [data-testid="stMetric"] { padding: 14px 12px; }
      [data-testid="stMetricValue"] { font-size: 1.3rem !important; }
    }
    </style>
    """, unsafe_allow_html=True)


# ── 初始化 Session State ──────────────────────────────────────
DEFAULTS = {
    # 向后兼容：单表键
    "df": None,                # 单表模式下的 DataFrame
    "profile": None,            # 单表模式下的 profile
    "file_name": "",            # 单表文件名
    # 多表支持
    "dfs": {},                  # {表名: DataFrame}
    "table_profiles": {},       # profile_multi_dataframe() 的返回值
    "join_suggestions": [],     # suggest_join_keys() 的返回值
    "file_names": [],           # 已上传的文件名列表
    # 通用
    "chat_history": [],
    "analysis_results": [],
    "font_ready": False,
    "config_expanded": False,
    "authenticated": not ACCESS_PASSWORD,
    "health_check": None,
    "smart_questions": [],
    "insight_pending": None,
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── 中文字体初始化 ─────────────────────────────────────────────
if not st.session_state.font_ready:
    font_name = setup_chinese_font()
    st.session_state.font_ready = True
    st.session_state.font_name = font_name


# ── 侧边栏 ─────────────────────────────────────────────────────
def render_sidebar():
    """渲染侧边栏：文件上传 + 设置"""
    with st.sidebar:
        # ── 签名元素：同心圆透镜品牌标记 ◎ ──
        st.markdown("""
        <div style="display:flex;align-items:center;margin-bottom:4px;">
          <div class="brand-mark"></div>
          <div>
            <div class="brand-name">AI 数据分析助手</div>
            <div class="brand-sub">Precision Analysis</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── 密码保护 ──
        if ACCESS_PASSWORD and not st.session_state.authenticated:
            st.markdown("---")
            pwd = st.text_input(
                "🔐 请输入访问密码",
                type="password",
                placeholder="请输入密码",
            )
            if pwd == ACCESS_PASSWORD:
                st.session_state.authenticated = True
                st.success("✅ 验证通过！")
                st.rerun()
            elif pwd:
                st.error("❌ 密码错误")
            st.stop()  # 未认证时停止渲染后续内容

        st.markdown("---")

        # ── 文件上传区 ──
        st.subheader("📁 上传数据")

        uploaded_files = st.file_uploader(
            "选择 CSV 或 Excel 文件（可多选）",
            type=["csv", "txt", "tsv", "xlsx", "xls"],
            accept_multiple_files=True,
            help=f"支持 CSV 和 Excel 格式，最大 {MAX_FILE_SIZE_MB} MB，可同时上传多个文件",
            label_visibility="collapsed",
        )

        if uploaded_files:
            # 检测文件名是否变化（有新文件或文件被移除）
            current_names = set(f.name for f in uploaded_files)
            existing_names = set(st.session_state.file_names)

            if current_names != existing_names:
                with st.spinner("正在解析文件..."):
                    try:
                        new_dfs = {}
                        for f in uploaded_files:
                            file_bytes = f.read()
                            ext = Path(f.name).suffix.lower()
                            if ext in (".xlsx", ".xls"):
                                df = load_excel(file_bytes)
                            else:
                                df = load_csv(file_bytes)
                            df = clean_column_names(df)

                            # 用文件名（无扩展名）作为表名
                            table_name = Path(f.name).stem
                            # 处理重名：如果已存在同名表，加数字后缀
                            orig_name = table_name
                            counter = 1
                            while table_name in new_dfs:
                                table_name = f"{orig_name}_{counter}"
                                counter += 1
                            new_dfs[table_name] = df

                        # 更新 session state
                        st.session_state.dfs = new_dfs
                        st.session_state.file_names = [f.name for f in uploaded_files]

                        # 构建多表 profiles
                        multi_profiles = profile_multi_dataframe(new_dfs)
                        st.session_state.table_profiles = multi_profiles

                        # 关联检测
                        if len(new_dfs) >= 2:
                            suggestions = suggest_join_keys(new_dfs)
                            st.session_state.join_suggestions = suggestions
                        else:
                            st.session_state.join_suggestions = []

                        # 向后兼容：单表时填充 df/profile/file_name
                        if len(new_dfs) == 1:
                            name = list(new_dfs.keys())[0]
                            st.session_state.df = new_dfs[name]
                            st.session_state.profile = multi_profiles["tables"][name]
                            st.session_state.file_name = st.session_state.file_names[0]
                        else:
                            st.session_state.df = None
                            st.session_state.profile = multi_profiles
                            st.session_state.file_name = ""

                        # 清空旧对话
                        st.session_state.chat_history = []
                        st.session_state.analysis_results = []
                        st.session_state.insight_pending = None

                        # 运行数据体检
                        with st.spinner("🔍 正在分析数据特征..."):
                            try:
                                if len(new_dfs) == 1:
                                    name = list(new_dfs.keys())[0]
                                    health = run_health_check(new_dfs[name], multi_profiles["tables"][name])
                                else:
                                    health = run_multi_health_check(new_dfs, multi_profiles)
                                st.session_state.health_check = health
                                st.session_state.smart_questions = generate_smart_questions(
                                    st.session_state.profile if st.session_state.profile else multi_profiles,
                                    health,
                                )
                            except Exception:
                                st.session_state.health_check = None
                                st.session_state.smart_questions = []

                        count = len(new_dfs)
                        total_rows = multi_profiles["total_rows"]
                        st.success(f"✅ 已加载 {count} 个文件，共 {total_rows} 行")
                    except Exception as e:
                        st.error(f"❌ 加载失败：{e}")

            # 显示已加载的文件信息
            if st.session_state.dfs:
                n_tables = len(st.session_state.dfs)
                if n_tables == 1:
                    name = list(st.session_state.dfs.keys())[0]
                    tp = st.session_state.table_profiles["tables"][name]
                    st.info(
                        f"**{st.session_state.file_names[0]}**\n\n"
                        f"📊 {tp['rows']} 行 × {tp['cols']} 列\n\n"
                        f"💾 {tp['memory_mb']} MB | 📝 编码：{tp.get('encoding', '?')}"
                    )
                else:
                    info_lines = [f"**{n_tables} 个文件已加载**\n"]
                    for name, df in st.session_state.dfs.items():
                        tp = st.session_state.table_profiles["tables"][name]
                        info_lines.append(f"· `df_{name}` — {tp['rows']}行 × {tp['cols']}列")
                    st.info("\n".join(info_lines))

                # 关联关系展示
                if st.session_state.join_suggestions:
                    with st.expander(f"🔗 检测到 {len(st.session_state.join_suggestions)} 个潜在关联"):
                        for s in st.session_state.join_suggestions:
                            st.markdown(
                                f"· `df_{s['table1']}`.{s['key']} ↔ "
                                f"`df_{s['table2']}`.{s['key']}"
                                f"（重合度 {s['overlap_pct']:.0%}）"
                            )

        st.markdown("---")

        # ── 设置区 ──
        st.subheader("⚙️ 设置")

        # API Provider 选择
        provider = st.selectbox(
            "AI 提供商",
            options=["anthropic", "openai"],
            index=0 if st.session_state.get("provider", "anthropic") == "anthropic" else 1,
            format_func=lambda x: "🤖 Anthropic Claude" if x == "anthropic" else "🧠 OpenAI GPT",
            help="选择使用哪个 AI 模型进行数据分析",
        )
        st.session_state.provider = provider

        # 模型名称（高级选项）
        with st.expander("🔧 高级设置"):
            custom_model = st.text_input(
                "模型名称（可选）",
                value="",
                placeholder="留空使用默认模型",
                help="例如：claude-sonnet-4-20250514 或 gpt-4o",
            )
            if custom_model:
                import os
                if provider == "anthropic":
                    os.environ["ANTHROPIC_MODEL"] = custom_model
                else:
                    os.environ["OPENAI_MODEL"] = custom_model

            timeout = st.slider(
                "代码执行超时（秒）",
                min_value=10,
                max_value=120,
                value=30,
                step=10,
            )
            if timeout != 30:
                import os
                os.environ["CODE_TIMEOUT_SECONDS"] = str(timeout)

        st.markdown("---")

        # ── 使用提示 ──
        with st.expander("💡 使用提示"):
            st.markdown("""
            **快速上手**
            1. 上传 CSV 数据文件
            2. 切换到「智能分析」标签页
            3. 用中文输入分析问题
            4. 在「分析报告」标签页导出报告

            **示例问题**
            - "数据有哪些列？每列含义是什么？"
            - "显示销售额最高的前10名"
            - "分析月度销售趋势"
            - "找出异常值"
            - "各地区的占比分布"

            **前置条件**
            需要在 `.env` 文件中配置 API Key（参考 `.env.example`）。
            """)


# ── 数据预览标签页 ─────────────────────────────────────────────
def render_preview_tab():
    """渲染数据预览标签页。支持单表和多表模式。"""
    if not st.session_state.dfs:
        st.info("👈 请先在左侧上传 CSV 或 Excel 文件（可多选）")
        _render_empty_state_guide()
        return

    # 多表：选择要查看的表
    table_names = list(st.session_state.dfs.keys())
    if len(table_names) > 1:
        selected = st.selectbox("📋 选择要查看的表：", table_names)
    else:
        selected = table_names[0]

    df = st.session_state.dfs[selected]
    profile = st.session_state.table_profiles["tables"][selected]

    # 顶部统计卡片
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("行数", f"{profile['rows']:,}")
    with col2:
        st.metric("列数", profile['cols'])
    with col3:
        st.metric("内存", f"{profile['memory_mb']} MB")
    with col4:
        st.metric("缺失值", f"{profile['missing_pct']}%")
    with col5:
        st.metric("编码", profile.get('encoding', '?'))

    # 数据表格
    st.subheader("📊 数据预览（前100行）")
    st.dataframe(
        df.head(100),
        use_container_width=True,
        height=400,
    )

    # 列信息
    st.subheader("📋 列信息")
    col_data = []
    for col in profile["columns"]:
        col_data.append({
            "列名": col["name"],
            "数据类型": col["dtype"],
            "缺失数量": f"{col['null_count']} ({col['null_pct']}%)",
            "唯一值数": col["unique_count"],
            "示例值": "、".join(col["sample_values"][:3]),
        })

    st.dataframe(
        pd.DataFrame(col_data),
        use_container_width=True,
        hide_index=True,
    )

    # 数值列统计
    if profile.get("summary_stats"):
        st.subheader("📈 数值列统计")
        stats_df = pd.DataFrame(profile["summary_stats"])
        st.dataframe(stats_df, use_container_width=True)


# ── 智能分析标签页 ─────────────────────────────────────────────
def render_analysis_tab():
    """渲染智能分析（对话）标签页。"""
    if not st.session_state.dfs:
        st.info("👈 请先在左侧上传 CSV 文件，然后开始分析")
        _render_empty_state_guide()
        return

    # 检查 LLM 是否可用
    llm = get_llm_provider()
    if llm is None:
        st.error(
            "⚠️ 未配置 API Key，无法使用 AI 分析功能。\n\n"
            "请按照以下步骤配置：\n"
            "1. 复制 `.env.example` 为 `.env`\n"
            "2. 在 `.env` 文件中填入你的 API Key\n"
            "3. 重启应用\n\n"
            "获取 API Key：\n"
            "- Anthropic: https://console.anthropic.com\n"
            "- OpenAI: https://platform.openai.com"
        )
        return

    # 显示对话历史中的分析结果
    for i, result in enumerate(st.session_state.analysis_results):
        with st.chat_message("user"):
            st.markdown(result["question"])
        with st.chat_message("assistant"):
            _display_analysis_result(result)

    # 输入框
    if prompt := st.chat_input("请输入你的分析问题，例如：显示销售额前10的产品..."):
        # 添加用户消息
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            _handle_analysis(prompt, llm)


def _handle_analysis(prompt: str, llm):
    """
    处理一次完整的分析对话：
    1. 调用 LLM 获取回复
    2. 提取代码块
    3. 安全执行代码
    4. 展示结果
    """
    # 获取数据和 profile（兼容单表/多表）
    if st.session_state.dfs:
        profile = st.session_state.profile if st.session_state.profile else st.session_state.table_profiles
        dfs_dict = st.session_state.dfs
    else:
        profile = st.session_state.profile
        dfs_dict = {"数据": st.session_state.df} if st.session_state.df is not None else {}

    # 构建系统提示词和消息
    system_prompt = build_system_prompt(profile, st.session_state.get("health_check"))
    messages = build_conversation_messages(
        system_prompt,
        st.session_state.chat_history[:-1],  # 不包含当前用户消息
        prompt,
    )

    # 第一步：调用 LLM
    thinking_placeholder = st.empty()
    response_placeholder = st.empty()

    full_response = ""
    try:
        thinking_placeholder.info("🤔 AI 正在思考...")

        for token in llm.chat(messages, stream=True):
            full_response += token
            response_placeholder.markdown(full_response + "▌")

        thinking_placeholder.empty()
        response_placeholder.markdown(full_response)

    except Exception as e:
        thinking_placeholder.empty()
        st.error(f"AI 调用失败：{e}")
        return

    # 第二步：提取代码
    codes = extract_code_from_response(full_response)

    if not codes:
        # 没有代码块，只是纯文本回答
        st.session_state.chat_history.append({"role": "assistant", "content": full_response})
        st.session_state.analysis_results.append({
            "question": prompt,
            "answer": full_response,
            "code": "",
            "stdout": "",
            "plotly_figures": [],
            "matplotlib_figures": [],
            "dataframes": [],
            "error": "",
        })
        return

    # 第三步：执行代码
    code = codes[0]  # 取第一个代码块

    with st.expander("🔍 查看生成的代码"):
        st.code(code, language="python")

    with st.spinner("⚡ 正在执行分析代码..."):
        try:
            result = execute_code(code, dfs_dict)
        except Exception as e:
            result = None
            st.error(f"代码执行异常：{e}")

    # 第四步：展示结果
    if result:
        _display_execution_result(result)

        # 保存到历史
        st.session_state.chat_history.append({"role": "assistant", "content": full_response})
        st.session_state.analysis_results.append({
            "question": prompt,
            "answer": full_response,
            "code": code,
            "stdout": result.stdout,
            "plotly_figures": result.plotly_figures,
            "matplotlib_figures": result.matplotlib_figures,
            "dataframes": result.dataframes,
            "error": result.error_message,
            "execution_time": result.execution_time,
        })
    else:
        st.session_state.chat_history.append({"role": "assistant", "content": full_response})


def _display_analysis_result(result: dict):
    """渲染一条历史分析结果。"""
    if result.get("answer") and not result.get("code"):
        # 纯文本回答
        st.markdown(result["answer"])
        return

    _display_execution_result(result)


def _display_execution_result(result):
    """渲染代码执行结果（stdout、图表、表格、错误）。
    兼容 ExecutionResult 对象和 dict 两种格式。
    """
    # 统一取值：兼容 dataclass 对象和 dict
    def get_val(key, default=None):
        if isinstance(result, dict):
            return result.get(key, default)
        return getattr(result, key, default)

    # print 输出
    stdout = get_val("stdout", "")
    if stdout:
        st.markdown("**📝 分析结果：**")
        st.markdown(f"```\n{stdout}\n```")

    # 错误信息
    error = get_val("error_message", "") or get_val("error", "")
    if error:
        st.warning(f"⚠️ {error}")

    # Plotly 图表
    plotly_figs = get_val("plotly_figures", [])
    if plotly_figs:
        for fig in plotly_figs:
            try:
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass

    # Matplotlib 图表
    mpl_figs = get_val("matplotlib_figures", [])
    if mpl_figs:
        for fig in mpl_figs:
            try:
                st.pyplot(fig)
            except Exception:
                pass

    # DataFrame 表格
    dataframes = get_val("dataframes", [])
    if dataframes:
        for df_item in dataframes:
            if isinstance(df_item, pd.DataFrame) and not df_item.empty:
                name = df_item.attrs.get("name", "")
                if name:
                    st.caption(f"📊 `{name}`")
                st.dataframe(df_item.head(100), use_container_width=True)

    # 执行时间
    exec_time = get_val("execution_time", 0)
    if exec_time:
        st.caption(f"⚡ 执行耗时：{exec_time:.2f} 秒")


# ── 分析报告标签页 ─────────────────────────────────────────────
def render_report_tab():
    """渲染分析报告标签页。"""
    if not st.session_state.dfs:
        st.info("👈 请先上传数据并进行一些分析，然后在此生成报告")
        return

    if not st.session_state.analysis_results:
        st.info("请先在 **智能分析** 标签页中提出分析问题，生成的报告将包含所有分析结果。")
        return

    st.subheader("📄 生成分析报告")

    col1, col2 = st.columns(2)
    with col1:
        report_title = st.text_input("报告标题", value="数据分析报告")
    with col2:
        report_subtitle = st.text_input("报告副标题", value="", placeholder="可选")

    # 包含的分析项
    st.caption(f"报告将包含 {len(st.session_state.analysis_results)} 轮分析对话的结果")

    # 生成按钮
    btn_col1, btn_col2, btn_col3 = st.columns(3)

    with btn_col1:
        if st.button("📄 生成 HTML 报告", use_container_width=True):
            with st.spinner("正在生成 HTML 报告..."):
                try:
                    html = generate_html_report(
                        st.session_state.profile,
                        st.session_state.analysis_results,
                        title=report_title,
                        subtitle=report_subtitle,
                    )
                    filepath = save_report(html, report_title, "html")
                    st.session_state.latest_html = html
                    st.session_state.latest_html_path = filepath
                    st.success(f"✅ 报告已生成！")
                except Exception as e:
                    st.error(f"生成失败：{e}")

    with btn_col2:
        if st.button("📝 生成 Markdown 报告", use_container_width=True):
            with st.spinner("正在生成 Markdown 报告..."):
                try:
                    md = generate_markdown_report(
                        st.session_state.profile,
                        st.session_state.analysis_results,
                        title=report_title,
                    )
                    filepath = save_report(md, report_title, "md")
                    st.session_state.latest_md = md
                    st.session_state.latest_md_path = filepath
                    st.success(f"✅ Markdown 报告已生成！")
                except Exception as e:
                    st.error(f"生成失败：{e}")

    with btn_col3:
        st.download_button(
            label="⬇️ 下载 HTML 报告",
            data=st.session_state.get("latest_html", ""),
            file_name=f"{report_title or 'report'}.html",
            mime="text/html",
            use_container_width=True,
            disabled=not st.session_state.get("latest_html"),
        )

    # 预览报告
    if st.session_state.get("latest_html"):
        with st.expander("👁️ 预览 HTML 报告"):
            st.components.v1.html(
                st.session_state.latest_html,
                height=600,
                scrolling=True,
            )

    # 清空会话
    st.markdown("---")
    if st.button("🗑️ 清空所有分析记录", type="secondary"):
        st.session_state.chat_history = []
        st.session_state.analysis_results = []
        st.session_state.latest_html = None
        st.session_state.latest_md = None
        st.rerun()


# ── 辅助函数 ───────────────────────────────────────────────────
def _render_empty_state_guide():
    """无数据时的引导页面。"""
    st.markdown("""
    <div style="text-align:center;padding:40px 0 20px;">
      <div class="brand-mark" style="width:56px;height:56px;margin:0 auto 20px;display:block;"></div>
      <h2 style="font-family:var(--font-serif);margin-bottom:8px;">上传数据，开始分析</h2>
      <p style="color:var(--text-secondary);font-size:0.95rem;">
        用自然语言提问，AI 自动生成分析结果与图表
      </p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    ---
    ### 🚀 三步开始

    **第 1 步：准备数据** — 将数据保存为 CSV 格式（Excel 可通过"另存为 → CSV"转换）。

    **第 2 步：上传文件** — 在左侧边栏拖拽或点击上传你的 CSV 文件，自动识别编码。

    **第 3 步：提问分析** — 切换到「智能分析」标签页，用中文输入你的问题。

    ---
    ### ❓ 常见问题示例

    | 场景 | 示例问题 |
    |------|---------|
    | 数据探索 | "数据有哪些列？每列含义是什么？" |
    | 排名排序 | "销售额最高的前10名" |
    | 趋势分析 | "各月份的销售趋势" |
    | 分布分析 | "用户年龄分布情况" |
    | 异常检测 | "帮我找出交易金额异常的数据" |
    | 综合报告 | "生成一份完整的业务分析报告" |

    ---
    ### 🔑 配置 API Key

    需要一个 AI API Key（二选一）：
    - **Anthropic Claude**：https://console.anthropic.com
    - **OpenAI GPT**：https://platform.openai.com

    将 Key 填入项目目录下的 `.env` 文件即可（参考 `.env.example`）。
    """)


# ── 智能提问引导 ────────────────────────────────────────────────
def generate_smart_questions(profile, health_check) -> list:
    """
    基于数据特征自动生成引导问题（不依赖 LLM）。

    支持单表和多表模式。

    Returns:
        [{"question": "...", "category": "...", "priority": "high|medium|low"}, ...]
    """
    questions = []
    findings = health_check.get("findings", []) if health_check else []

    # 检测是否为多表模式
    is_multi = "tables" in profile
    if is_multi:
        first_name = list(profile["tables"].keys())[0]
        first_profile = profile["tables"][first_name]
    else:
        first_profile = profile

    numeric_cols = first_profile.get("numeric_columns", [])
    cat_cols = [c["name"] for c in first_profile.get("columns", [])
                if "int" not in c["dtype"] and "float" not in c["dtype"]]

    added = set()  # 去重

    def _add(q, category, priority="medium"):
        key = q[:30]
        if key not in added:
            added.add(key)
            questions.append({"question": q, "category": category, "priority": priority})

    # 规则 1：有高相关性列 → 关联分析
    for f in findings:
        if f.get("category") == "correlation":
            r = f.get("correlation", 0)
            _add(
                f"「{f.get('col1')}」和「{f.get('col2')}」的相关性很强（r={r:.2f}），帮我分析它们之间的关系，画散点图",
                "关联分析",
                "high",
            )

    # 规则 2：有异常值 → 异常分析
    for f in findings:
        if f.get("category") == "outlier" and f.get("severity") in ("high", "medium"):
            col = f.get("column", "")
            _add(
                f"「{col}」中检测到 {f.get('outlier_count', '多')} 个异常值，帮我深入分析这些异常数据的特点",
                "异常分析",
                "high",
            )

    # 规则 3：有时间列 → 趋势分析
    for f in findings:
        if f.get("category") == "time_pattern" and f.get("severity") == "low":
            col = f.get("column", "")
            if numeric_cols:
                target = numeric_cols[0]
                _add(
                    f"按「{col}」分析「{target}」的时间变化趋势",
                    "趋势分析",
                    "high",
                )
            break  # 只生成一条时间相关

    # 规则 4：有类别严重失衡 → 分层分析
    for f in findings:
        if f.get("category") == "imbalance" and f.get("severity") in ("high", "medium"):
            col = f.get("column", "")
            dominant = f.get("dominant_value", "")
            if numeric_cols:
                target = numeric_cols[0]
                _add(
                    f"「{col}」中「{dominant}」占比过高（{f.get('dominant_pct', 0)*100:.0f}%），按「{col}」分组对比「{target}」的差异",
                    "分组对比",
                    "medium",
                )

    # 规则 5：有偏态分布 → 分布分析
    for f in findings:
        if f.get("category") == "distribution" and f.get("severity") in ("high", "medium"):
            col = f.get("column", "")
            _add(
                f"「{col}」分布不均匀，帮我分析其分布特征并画直方图",
                "分布分析",
                "medium",
            )

    # 规则 6：高缺失率列 → 缺失分析
    for f in findings:
        if f.get("category") == "missing" and f.get("severity") in ("high", "medium"):
            col = f.get("column", "")
            _add(
                f"「{col}」缺失值较多，分析缺失值对整体数据的影响",
                "数据质量",
                "medium",
            )

    # 通用推荐（确保至少有 4 条）
    if numeric_cols:
        # Top N 排名
        _add(
            f"显示「{numeric_cols[0]}」最高的前10名",
            "排名分析",
            "low",
        )
        # 汇总统计
        if len(numeric_cols) >= 2:
            _add(
                f"按主要维度汇总「{numeric_cols[0]}」和「{numeric_cols[1]}」，找出关键特征",
                "汇总分析",
                "low",
            )

    if cat_cols and numeric_cols:
        _add(
            f"按「{cat_cols[0]}」分组，对比各组的「{numeric_cols[0]}」差异",
            "分组对比",
            "low",
        )

    # 按优先级排序
    # 多表关联分析问题
    if is_multi and len(profile["tables"]) >= 2:
        names = list(profile["tables"].keys())
        join_suggestions = st.session_state.get("join_suggestions", [])
        if join_suggestions:
            # 有关联键建议 → 直接生成 JOIN 分析问题
            top_join = join_suggestions[0]
            _add(
                f"把 {top_join['table1']} 和 {top_join['table2']} 按 {top_join['key']} 关联，分析关联后的数据特征",
                "关联分析",
                "high",
            )
        else:
            # 无关联键 → 提示探索
            _add(
                f"探索 {names[0]} 和 {names[1]} 中可能存在的关联字段",
                "关联分析",
                "high",
            )
        _add(
            f"同时分析 {', '.join(names[:3])} 的数据概况",
            "关联分析",
            "medium",
        )

    priority_order = {"high": 0, "medium": 1, "low": 2}
    questions.sort(key=lambda q: priority_order.get(q["priority"], 2))

    # 最多返回 8 条（多表模式给更多选择）
    return questions[:8]


# ── 数据洞察标签页 ─────────────────────────────────────────────
def render_insight_tab():
    """渲染数据洞察标签页：体检结果 + 智能提问引导"""
    if not st.session_state.dfs:
        st.info("👈 请先在左侧上传 CSV 文件，上传后将自动生成数据洞察")
        return

    health = st.session_state.health_check

    if health is None:
        st.warning("数据体检结果不可用，请重新上传文件。")
        return

    quality = health.get("quality_score", {})
    findings = health.get("findings", [])

    # ═══ 区域 1：数据质量仪表盘 ═══
    st.markdown("### 📊 数据质量仪表盘")

    score = quality.get("total", 0)
    grade = quality.get("grade", "N/A")
    grade_color = quality.get("grade_color", "#91939B")

    # 质量总评分（大数字 + 进度条）
    col_score, col_dims = st.columns([1, 3])

    with col_score:
        # 环形进度条效果：用大数字 + 颜色 + 星级
        st.markdown(f"""
        <div style="text-align:center;padding:16px 0;">
          <div style="font-family:var(--font-serif);font-size:3rem;font-weight:700;color:{grade_color};line-height:1;">
            {score}
          </div>
          <div style="font-size:0.8rem;color:var(--text-muted);margin-top:4px;">/ 100</div>
          <div style="font-size:1rem;font-weight:600;color:{grade_color};margin-top:8px;">
            {grade}
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_dims:
        dims = quality.get("dimensions", {})
        dim_labels = {
            "completeness": ("完整性", "缺失值越少分越高"),
            "consistency": ("一致性", "重复数据越少分越高"),
            "usability": ("可用性", "异常值、常量列越少分越高"),
            "diversity": ("多样性", "类别分布越均衡分越高"),
        }
        dim_cols = st.columns(4)
        for i, (key, (label, hint)) in enumerate(dim_labels.items()):
            val = dims.get(key, 0)
            max_val = {"completeness": 40, "consistency": 25, "usability": 25, "diversity": 10}[key]
            pct = val / max_val if max_val > 0 else 0
            if pct >= 0.85:
                color = "#10987A"
            elif pct >= 0.6:
                color = "#D97706"
            else:
                color = "#E0557A"
            with dim_cols[i]:
                st.metric(
                    label=f"{label} {val}/{max_val}",
                    value=f"{pct:.0%}",
                    help=hint,
                )

    st.markdown("---")

    # ═══ 区域 2：关键发现 ═══
    st.markdown("### 🔍 关键发现")

    severity_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}
    severity_label = {"high": "严重", "medium": "注意", "low": "参考"}
    category_labels = {
        "missing": "缺失值",
        "outlier": "异常值",
        "correlation": "相关性",
        "distribution": "分布形态",
        "imbalance": "类别失衡",
        "time_pattern": "时间模式",
        "duplicate": "重复数据",
        "constant_column": "常量列",
    }

    if findings:
        # 统计摘要
        high_count = health.get("high_severity_count", 0)
        medium_count = health.get("medium_severity_count", 0)
        low_count = health.get("low_severity_count", 0)

        summary_cols = st.columns(3)
        with summary_cols[0]:
            st.metric("🔴 严重问题", high_count)
        with summary_cols[1]:
            st.metric("🟡 需要关注", medium_count)
        with summary_cols[2]:
            st.metric("🟢 参考信息", low_count)

        st.markdown("---")

        # 发现卡片（最多显示 10 条，其余折叠）
        display_findings = findings[:10]
        for f in display_findings:
            sev = f.get("severity", "low")
            cat = f.get("category", "")
            cat_label = category_labels.get(cat, cat)
            emoji = severity_emoji.get(sev, "🟢")

            with st.expander(
                f"{emoji} [{cat_label}] {f.get('title', '')}",
                expanded=(sev == "high"),
            ):
                st.markdown(f.get("detail", ""))
                st.caption(f"严重程度：{severity_label.get(sev, sev)} | 类别：{cat_label}")

        if len(findings) > 10:
            st.info(f"还有 {len(findings) - 10} 条发现未显示，请查看数据预览了解更多。")
    else:
        st.success("✅ 数据质量良好，未发现明显问题。")

    st.markdown("---")

    # ═══ 区域 3：推荐分析方向（内联分析） ═══
    st.markdown("### 💡 推荐分析方向")
    st.caption("点击下方问题，直接在下方查看分析结果")

    # ── 用 if/else 彻底分离两种状态：看问题列表 vs 看分析结果 ──
    if st.session_state.get("insight_pending"):
        # ═══ 正在执行分析 ═══
        question = st.session_state.insight_pending
        st.session_state.insight_pending = None  # 立即清除，防止重复执行

        llm = get_llm_provider()
        if llm is None:
            st.error("未配置 API Key，无法进行分析。请在 .env 文件中配置。")
        else:
            st.markdown("---")
            st.markdown("### 🔬 分析结果")

            st.session_state.chat_history.append({"role": "user", "content": question})

            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                _handle_analysis(question, llm)

        st.markdown("---")
        # 返回按钮：分析完成后可以回到问题列表
        # (insight_pending 已在上面清为 None，按钮点击自动重跑后回到问题列表)
        st.button("← 返回推荐问题", type="secondary")

    else:
        # ═══ 显示推荐问题列表 ═══
        questions = st.session_state.get("smart_questions", [])
        if not questions:
            questions = generate_smart_questions(st.session_state.profile, health)
            st.session_state.smart_questions = questions

        if questions:
            cat_colors = {
                "关联分析": "#4F3CC5",
                "异常分析": "#E0557A",
                "趋势分析": "#10987A",
                "分组对比": "#D97706",
                "分布分析": "#4B8BBE",
                "数据质量": "#8B6F47",
                "排名分析": "#6C8EBF",
                "汇总分析": "#82B366",
            }

            for i, q in enumerate(questions):
                cat = q.get("category", "")
                cat_color = cat_colors.get(cat, "#91939B")

                col_btn, col_label = st.columns([0.06, 0.94])
                with col_btn:
                    if st.button(
                        "▶",
                        key=f"insight_q_{i}",
                        help="点击直接分析",
                        use_container_width=True,
                    ):
                        st.session_state.insight_pending = q["question"]
                        # 不需要 st.rerun()，Streamlit 按钮点击自动触发重跑
                with col_label:
                    st.markdown(
                        f"<span style='display:inline-block;background:{cat_color}15;color:{cat_color};"
                        f"padding:2px 10px;border-radius:3px;font-size:0.7rem;font-weight:600;"
                        f"margin-right:6px;'>{cat}</span>"
                        f"<span style='font-size:0.9rem;'>{q['question']}</span>",
                        unsafe_allow_html=True,
                    )
        else:
            st.info("暂无推荐问题，请先在智能分析标签页中提问。")

    st.markdown("---")

    # ═══ 区域 4（可选）：AI 数据故事 ═══
    st.markdown("### 🤖 AI 数据故事")
    st.caption("让 AI 用通俗易懂的语言解读你的数据")

    if st.button("✨ 生成数据洞察故事", type="secondary", use_container_width=True):
        llm = get_llm_provider()
        if llm is None:
            st.error("未配置 API Key，无法生成数据故事。请在 .env 文件中配置。")
        else:
            with st.spinner("🤔 AI 正在解读你的数据..."):
                try:
                    story_prompt = build_insight_story_prompt(
                        st.session_state.profile, health
                    )
                    # 非流式调用，省 token
                    story = llm.chat(
                        [{"role": "user", "content": story_prompt}],
                        stream=False,
                    )
                    st.markdown(story)
                except Exception as e:
                    st.error(f"生成失败：{e}")


# ── 主界面 ─────────────────────────────────────────────────────
def main():
    inject_custom_css()
    render_sidebar()

    # 主区域标签页
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 数据预览",
        "💬 智能分析",
        "🔍 数据洞察",
        "📄 分析报告",
    ])

    with tab1:
        render_preview_tab()

    with tab2:
        render_analysis_tab()

    with tab3:
        render_insight_tab()

    with tab4:
        render_report_tab()


if __name__ == "__main__":
    main()
