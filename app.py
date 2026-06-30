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
    page_icon="🧠",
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
from modules.data_loader import load_csv, profile_dataframe, clean_column_names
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
from prompts.system_prompt import build_system_prompt

# ── 自定义 CSS（工坊精工 × 玻璃花园） ─────────────────────
def inject_custom_css():
    st.markdown("""
    <style>
    .stApp { background: #F7F5F3; }
    [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E5E2DF; }
    .stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid #E5E2DF; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 0 !important; border-bottom: 2px solid transparent;
        color: #6B6B6B; font-weight: 500; padding: 10px 20px; transition: all 0.2s;
    }
    .stTabs [data-baseweb="tab"]:hover { color: #1C1C1C; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #1C1C1C; border-bottom-color: #C27848 !important; font-weight: 600;
    }
    [data-testid="stMetric"] {
        background: #FFFFFF; padding: 18px 16px; border-top: 3px solid #C27848;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        transition: transform 0.2s cubic-bezier(0.2,0,0,1), box-shadow 0.2s cubic-bezier(0.2,0,0,1);
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-4px); box-shadow: 0 6px 20px rgba(0,0,0,0.06);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.62rem !important; text-transform: uppercase;
        letter-spacing: 0.12em; color: #949494 !important;
    }
    [data-testid="stMetricValue"] { font-size: 1.6rem !important; font-weight: 600; color: #1C1C1C !important; }
    [data-testid="stMetricDelta"] { color: #0052CC !important; }
    .stDataFrame thead th {
        font-size: 0.65rem !important; text-transform: uppercase;
        letter-spacing: 0.1em; color: #949494 !important; border-bottom: 1px solid #1C1C1C !important;
    }
    .stDataFrame tbody tr:hover td { background: #FAFAF8; }
    [data-testid="stChatMessage"] { border-radius: 0 !important; }
    [data-testid="stChatMessage"][data-testid="user-message"] { background: #1C1C1C !important; }
    [data-testid="stChatMessage"][data-testid="assistant-message"] {
        background: #FFFFFF !important; border: 1px solid #E5E2DF !important; border-left: 3px solid #C27848 !important;
    }
    [data-testid="stChatInput"] textarea { border: 1px solid #E5E2DF !important; border-radius: 0 !important; }
    .stButton > button {
        border-radius: 0 !important; background: #1C1C1C !important; color: #fff !important;
        border: none; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; font-size: 0.82rem;
    }
    .stButton > button:hover { opacity: 0.85; }
    [data-testid="stFileUploader"] section {
        border: 2px dashed #E5E2DF !important; border-radius: 0 !important;
        transition: border-color 0.2s, transform 0.2s;
    }
    [data-testid="stFileUploader"] section:hover { border-color: #C27848 !important; transform: translateY(-2px); }
    [data-testid="stExpander"] summary { font-weight: 600; color: #6B6B6B; }
    .stCodeBlock { border-radius: 0 !important; border-left: 3px solid #C27848 !important; }
    .stAlert { border-radius: 0 !important; border-left: 3px solid #C27848 !important; }
    </style>
    """, unsafe_allow_html=True)


# ── 初始化 Session State ──────────────────────────────────────
DEFAULTS = {
    "df": None,
    "profile": None,
    "chat_history": [],
    "analysis_results": [],
    "font_ready": False,
    "file_name": "",
    "config_expanded": False,
    "authenticated": not ACCESS_PASSWORD,  # 没设密码则默认已认证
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
        st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
        st.title("🧠 AI 数据分析助手")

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

        uploaded_file = st.file_uploader(
            "选择 CSV 文件",
            type=["csv", "txt", "tsv"],
            help=f"支持 CSV 格式文件，最大 {MAX_FILE_SIZE_MB} MB",
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            # 检查是否是同一个文件（避免重复加载）
            if st.session_state.file_name != uploaded_file.name:
                with st.spinner("正在解析文件..."):
                    try:
                        file_bytes = uploaded_file.read()
                        df = load_csv(file_bytes)
                        df = clean_column_names(df)
                        profile = profile_dataframe(df)
                        profile["file_size_mb"] = round(len(file_bytes) / (1024 * 1024), 2)

                        st.session_state.df = df
                        st.session_state.profile = profile
                        st.session_state.file_name = uploaded_file.name
                        # 新文件上传时清空旧对话
                        st.session_state.chat_history = []
                        st.session_state.analysis_results = []

                        st.success(f"✅ 已加载：{uploaded_file.name}")
                    except Exception as e:
                        st.error(f"❌ 加载失败：{e}")

            # 已加载的文件信息
            if st.session_state.profile:
                p = st.session_state.profile
                st.info(
                    f"**{st.session_state.file_name}**\n\n"
                    f"📊 {p['rows']} 行 × {p['cols']} 列\n\n"
                    f"💾 {p['memory_mb']} MB | 📝 编码：{p.get('encoding', '?')}"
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
            ### 快速上手
            1. 上传你的 CSV 数据文件
            2. 切换到 **智能分析** 标签页
            3. 用中文输入分析问题
            4. 在 **分析报告** 标签页导出报告

            ### 示例问题
            - "数据有哪些列？每列含义是什么？"
            - "显示销售额最高的前10名"
            - "分析月度销售趋势"
            - "找出异常值"
            - "各地区的占比分布"

            ### 前置条件
            需要在 `.env` 文件中配置 API Key。
            如未配置，请参考 `.env.example`。
            """)


# ── 数据预览标签页 ─────────────────────────────────────────────
def render_preview_tab():
    """渲染数据预览标签页。"""
    if st.session_state.df is None:
        st.info("👈 请先在左侧上传 CSV 文件")
        _render_empty_state_guide()
        return

    df = st.session_state.df
    profile = st.session_state.profile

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
    if st.session_state.df is None:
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
    profile = st.session_state.profile
    df = st.session_state.df

    # 构建系统提示词和消息
    system_prompt = build_system_prompt(profile)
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
            result = execute_code(code, df)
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
    if st.session_state.df is None:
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
    ---
    ### 🚀 三步开始使用

    **第 1 步：准备数据**
    将你的数据保存为 CSV 格式。Excel 文件可以通过"另存为 → CSV"转换。

    **第 2 步：上传文件**
    在左侧边栏拖拽或点击上传你的 CSV 文件。

    **第 3 步：开始分析**
    切换到「智能分析」标签页，用中文提问即可！

    ---
    ### ❓ 能用中文问什么问题？

    | 场景 | 示例问题 |
    |------|---------|
    | 数据探索 | "这个数据有哪些列？每列是什么意思？" |
    | 排序排名 | "销售额最高的前10个产品是哪些？" |
    | 趋势分析 | "各月份的销售趋势如何？" |
    | 分布分析 | "用户年龄的分布情况是怎样的？" |
    | 对比分析 | "不同地区的客单价对比" |
    | 异常检测 | "帮我找出交易金额异常的数据" |
    | 综合报告 | "生成一份完整的业务分析报告" |

    ---
    ### 🔑 需要准备什么？

    只需要一个 **AI API Key**（二选一，推荐 Claude）：
    - **Anthropic Claude**：https://console.anthropic.com 注册获取
    - **OpenAI GPT**：https://platform.openai.com 注册获取

    将 Key 填入项目目录下的 `.env` 文件即可（参考 `.env.example`）。
    """)


# ── 主界面 ─────────────────────────────────────────────────────
def main():
    inject_custom_css()
    render_sidebar()

    # 主区域标签页
    tab1, tab2, tab3 = st.tabs([
        "📊 数据预览",
        "💬 智能分析",
        "📄 分析报告",
    ])

    with tab1:
        render_preview_tab()

    with tab2:
        render_analysis_tab()

    with tab3:
        render_report_tab()


if __name__ == "__main__":
    main()
