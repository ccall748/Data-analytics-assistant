"""
报告生成模块

将分析对话中的所有结果组装成一份完整的业务分析报告，
支持 HTML（含交互式图表）、Markdown、PDF 三种格式导出。
"""
import io
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from jinja2 import Template
from matplotlib.figure import Figure

from config import OUTPUT_DIR, REPORT_TEMPLATE


def generate_html_report(
    profile: dict,
    conversation: list[dict],
    title: str = "数据分析报告",
    subtitle: str = "",
) -> str:
    """
    生成完整的 HTML 分析报告。

    Args:
        profile: 数据概况（来自 data_loader.profile_dataframe）
        conversation: 对话历史列表，每条包含：
            - question: 用户问题
            - answer: AI 回答文本
            - code: 执行的代码
            - stdout: print 输出
            - plotly_figures: Plotly 图表列表
            - matplotlib_figures: Matplotlib 图表列表
            - dataframes: 结果 DataFrame 列表
            - error: 错误信息
        title: 报告标题
        subtitle: 副标题

    Returns:
        完整的 HTML 字符串
    """
    # 读取模板
    if REPORT_TEMPLATE.exists():
        template_content = REPORT_TEMPLATE.read_text(encoding="utf-8")
    else:
        template_content = _get_default_template()

    template = Template(template_content)

    # 收集所有图表 HTML
    charts_html = []
    tables_html = []

    for item in conversation:
        # Plotly 图表 → HTML div
        for fig in item.get("plotly_figures", []):
            if isinstance(fig, go.Figure):
                try:
                    chart_div = fig.to_html(
                        include_plotlyjs=False,  # CDN加载，不嵌入库
                        full_html=False,
                    )
                    charts_html.append(chart_div)
                except Exception:
                    pass

        # Matplotlib 图表 → Base64 图片
        for fig in item.get("matplotlib_figures", []):
            if isinstance(fig, Figure):
                try:
                    buf = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                    buf.seek(0)
                    import base64
                    img_b64 = base64.b64encode(buf.read()).decode("utf-8")
                    img_html = (
                        f'<img src="data:image/png;base64,{img_b64}" '
                        f'style="max-width:100%;border-radius:8px;" alt="chart">'
                    )
                    charts_html.append(img_html)
                except Exception:
                    pass

        # DataFrame → HTML 表格
        for df in item.get("dataframes", []):
            if isinstance(df, pd.DataFrame) and not df.empty:
                try:
                    table_html = df.head(50).to_html(
                        classes="dataframe",
                        border=0,
                        index=True,
                    )
                    tables_html.append(table_html)
                except Exception:
                    pass

    # 收集所有分析输出拼接为结论
    conclusions_parts = []
    for item in conversation:
        if item.get("stdout"):
            conclusions_parts.append(item["stdout"])
    conclusions = "\n\n".join(conclusions_parts) if conclusions_parts else ""

    # 检测多表模式
    if "tables" in profile:
        # 多表：汇总第一张表的信息作为概况
        first_name = list(profile["tables"].keys())[0]
        first_profile = profile["tables"][first_name]
        rows_val = profile.get("total_rows", first_profile["rows"])
        cols_val = profile.get("total_cols", first_profile["cols"])
        memory_val = sum(p.get("memory_mb", 0) for p in profile["tables"].values())
        missing_val = first_profile.get("missing_pct", 0)
        columns_val = first_profile.get("columns", [])
        subtitle_base = f"基于 {profile.get('table_count', 1)} 张表、{rows_val} 行数据的自动分析"
    else:
        rows_val = profile.get("rows", 0)
        cols_val = profile.get("cols", 0)
        memory_val = profile.get("memory_mb", 0)
        missing_val = profile.get("missing_pct", 0)
        columns_val = profile.get("columns", [])
        subtitle_base = f"基于 {rows_val} 行数据的自动分析"

    # 渲染模板
    html = template.render(
        title=title,
        subtitle=subtitle or subtitle_base,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        rows=rows_val,
        cols=cols_val,
        memory_mb=memory_val,
        missing_pct=missing_val,
        columns=columns_val,
        conversation=conversation,
        charts_html=charts_html,
        tables_html=tables_html,
        conclusions=conclusions,
    )

    return html


def generate_markdown_report(
    profile: dict,
    conversation: list[dict],
    title: str = "数据分析报告",
) -> str:
    """
    生成 Markdown 格式的分析报告（纯文本，适合导出到其他工具）。
    """
    lines = []
    lines.append(f"# 📊 {title}")
    lines.append(f"")
    lines.append(f"> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 检测多表模式
    if "tables" in profile:
        lines.append(f"> 数据规模：{profile.get('table_count', 1)} 张表，"
                      f"共 {profile.get('total_rows', 0)} 行 × {profile.get('total_cols', 0)} 列")
        lines.append(f"")
        for table_name, table_profile in profile["tables"].items():
            lines.append(f"## 📋 {table_name}（{table_profile['rows']} 行 × {table_profile['cols']} 列）")
            lines.append(f"")
            lines.append(f"| 列名 | 类型 | 缺失数 | 唯一值 |")
            lines.append(f"|------|------|--------|--------|")
            for col in table_profile["columns"]:
                lines.append(
                    f"| {col['name']} | {col['dtype']} | "
                    f"{col['null_count']} ({col['null_pct']}%) | {col['unique_count']} |"
                )
            lines.append(f"")
    else:
        lines.append(f"> 数据规模：{profile['rows']} 行 × {profile['cols']} 列")
        lines.append(f"> 缺失值：{profile['missing_pct']}%")
        lines.append(f"")
        lines.append(f"## 📋 数据概览")
        lines.append(f"")
        lines.append(f"| 列名 | 类型 | 缺失数 | 唯一值 |")
        lines.append(f"|------|------|--------|--------|")
        for col in profile["columns"]:
            lines.append(
                f"| {col['name']} | {col['dtype']} | "
                f"{col['null_count']} ({col['null_pct']}%) | {col['unique_count']} |"
            )
        lines.append(f"")

    # 分析过程
    for i, item in enumerate(conversation, 1):
        lines.append(f"## 🔍 分析 {i}：{item.get('question', '')}")
        lines.append(f"")
        if item.get("stdout"):
            lines.append(f"```")
            lines.append(item["stdout"])
            lines.append(f"```")
            lines.append(f"")
        if item.get("error"):
            lines.append(f"> ⚠️ 错误：{item['error']}")
            lines.append(f"")
        # 表格
        for df in item.get("dataframes", []):
            if isinstance(df, pd.DataFrame) and not df.empty:
                lines.append(df.head(30).to_markdown(index=False))
                lines.append(f"")

    lines.append(f"---")
    lines.append(f"*本报告由 AI 数据分析助手自动生成*")

    return "\n".join(lines)


def generate_pdf_report(html_content: str) -> bytes:
    """
    将 HTML 报告转换为 PDF。

    使用 fpdf2 库生成纯文本 PDF（不支持 CSS 渲染）。
    如需保留完整格式，建议用户在浏览器中打开 HTML 报告后"打印为 PDF"。
    """
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()

    # 尝试使用中文字体
    font_paths = [
        "C:/Windows/Fonts/msyh.ttc",       # Microsoft YaHei
        "C:/Windows/Fonts/simhei.ttf",      # SimHei
        "C:/Windows/Fonts/simsun.ttc",      # SimSun
    ]

    font_added = False
    for fp in font_paths:
        if Path(fp).exists():
            try:
                pdf.add_font("CJK", "", fp, uni=True)
                pdf.set_font("CJK", "", 11)
                font_added = True
                break
            except Exception:
                continue

    if not font_added:
        # 无中文字体时使用内置字体（仅支持 ASCII）
        pdf.set_font("Helvetica", "", 11)
        pdf.cell(0, 10,
                 "WARNING: No Chinese font found. Chinese characters may be garbled.",
                 ln=True)

    # 从 HTML 中提取纯文本
    import re
    text = re.sub(r"<[^>]+>", "", html_content)
    text = re.sub(r"\n{3,}", "\n\n", text)

    for line in text.split("\n"):
        if line.strip():
            try:
                pdf.cell(0, 8, line.strip(), ln=True)
            except Exception:
                pass  # 跳过无法渲染的字符

    return pdf.output()


def save_report(content: str, filename: str, report_type: str = "html") -> Path:
    """
    保存报告到 outputs 目录。

    Args:
        content: 报告内容（HTML 或 Markdown 字符串）
        filename: 文件名（不含路径）
        report_type: "html" | "md" | "pdf"

    Returns:
        保存的文件路径
    """
    if not filename:
        safe_name = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        # 清理文件名
        safe_name = "".join(c for c in filename if c.isalnum() or c in "._- ")[:50]
        safe_name = safe_name.strip().replace(" ", "_")

    ext = {"html": ".html", "md": ".md", "pdf": ".pdf"}.get(report_type, ".html")
    file_path = OUTPUT_DIR / f"{safe_name}{ext}"

    if report_type == "pdf":
        file_path.write_bytes(content)
    else:
        file_path.write_text(content, encoding="utf-8")

    return file_path


def _get_default_template() -> str:
    """当模板文件不存在时使用的内嵌默认模板。"""
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>{{ title }}</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { font-family: "Microsoft YaHei", sans-serif; max-width: 900px; margin: 0 auto; padding: 40px 20px; }
        h1 { color: #4E79A7; }
        h2 { color: #4E79A7; border-left: 4px solid #4E79A7; padding-left: 12px; margin-top: 32px; }
        table { width: 100%; border-collapse: collapse; margin: 12px 0; }
        th { background: #4E79A7; color: white; padding: 8px 12px; text-align: left; }
        td { padding: 6px 12px; border-bottom: 1px solid #eee; }
        .chart-container { margin: 20px 0; }
        .stats-grid { display: flex; gap: 16px; flex-wrap: wrap; }
        .stat-card { background: #f0f5ff; padding: 16px 24px; border-radius: 8px; text-align: center; }
        .stat-card .value { font-size: 1.6em; font-weight: bold; color: #4E79A7; }
        .cover { background: linear-gradient(135deg, #4E79A7, #76B7B2); color: white; padding: 60px 40px; border-radius: 12px; text-align: center; margin-bottom: 32px; }
    </style>
</head>
<body>
    <div class="cover"><h1>{{ title }}</h1><p>{{ subtitle }}</p><p>生成时间：{{ generated_at }}</p></div>
    <h2>📋 数据概览</h2>
    <div class="stats-grid">
        <div class="stat-card"><div class="value">{{ rows }}</div>行</div>
        <div class="stat-card"><div class="value">{{ cols }}</div>列</div>
        <div class="stat-card"><div class="value">{{ memory_mb }} MB</div></div>
        <div class="stat-card"><div class="value">{{ missing_pct }}%</div>缺失</div>
    </div>
    <table><tr><th>列名</th><th>类型</th><th>缺失</th><th>唯一值</th></tr>
    {% for col in columns %}
    <tr><td>{{ col.name }}</td><td>{{ col.dtype }}</td><td>{{ col.null_count }} ({{ col.null_pct }}%)</td><td>{{ col.unique_count }}</td></tr>
    {% endfor %}</table>
    {% if charts_html %}
    <h2>📈 可视化图表</h2>
    {% for chart in charts_html %}<div class="chart-container">{{ chart | safe }}</div>{% endfor %}
    {% endif %}
    {% if conclusions %}<h2>🎯 分析结论</h2><pre style="white-space:pre-wrap;">{{ conclusions }}</pre>{% endif %}
    <p style="text-align:center;color:#999;">AI 数据分析助手自动生成 | {{ generated_at }}</p>
</body>
</html>"""
