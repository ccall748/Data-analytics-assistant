"""
可视化辅助模块

提供中文字体自动检测配置和图表辅助函数。
确保在 Windows 中文环境下图表中的中文标签能正常显示。
"""
import os
import sys
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # 非交互式后端，避免弹出窗口
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

from config import CHINESE_FONT_CANDIDATES, CHART_COLORS


def _find_chinese_font() -> Optional[str]:
    """
    在系统中搜索可用的中文字体。

    搜索策略：
    1. 遍历 matplotlib 已知字体
    2. 按 CHINESE_FONT_CANDIDATES 优先级匹配
    3. 在 Windows Fonts 目录直接搜索

    Returns:
        字体名称（如 "Microsoft YaHei"），未找到返回 None
    """
    # 获取系统所有字体
    available_fonts = {f.name for f in fm.fontManager.ttflist}

    # 按优先级查找
    for font_name in CHINESE_FONT_CANDIDATES:
        if font_name in available_fonts:
            return font_name

    # 在 Windows Fonts 目录搜索 CJK 字体
    if sys.platform == "win32":
        font_dirs = [
            Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft\\Windows\\Fonts",
        ]
        cjk_keywords = ["YaHei", "SimHei", "SimSun", "Deng", "Fang", "Kai", "Ming", "Song", "Hei", "CJK"]
        for font_dir in font_dirs:
            if font_dir.exists():
                for font_file in font_dir.glob("*.ttf"):
                    for kw in cjk_keywords:
                        if kw.lower() in font_file.stem.lower():
                            try:
                                # 注册字体
                                fm.fontManager.addfont(str(font_file))
                                # 重建字体列表
                                fm._load_fontmanager(try_read_cache=False)
                                return font_file.stem
                            except Exception:
                                pass

    return None


def setup_chinese_font() -> str:
    """
    配置 matplotlib 中文字体。

    在应用启动时调用一次，设置全局默认字体。
    同时修复负号显示问题。

    Returns:
        实际使用的字体名称
    """
    font_name = _find_chinese_font()

    if font_name:
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans",
                                             "Arial", "Helvetica"]
        plt.rcParams["font.family"] = "sans-serif"
    else:
        # 没有中文字体时的 fallback
        warnings.warn(
            "未找到中文字体，图表中的中文可能显示为方框。\n"
            "建议安装中文字体（如 Microsoft YaHei 或 Source Han Sans）。"
        )
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

    # 修复负号显示
    plt.rcParams["axes.unicode_minus"] = False

    # 设置默认图表大小和DPI
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["figure.dpi"] = 100
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["savefig.bbox"] = "tight"

    return font_name or "sans-serif (no Chinese support)"


def get_chart_color_palette(n: int = 10) -> list[str]:
    """获取图表配色列表。"""
    if n <= len(CHART_COLORS):
        return CHART_COLORS[:n]
    # 如果颜色不够，循环使用
    repeats = (n + len(CHART_COLORS) - 1) // len(CHART_COLORS)
    return (CHART_COLORS * repeats)[:n]


# ── 以下是提供给 LLM 代码中可用的辅助函数 ──

def auto_chart_type(df: pd.DataFrame, x_col: str, y_col: str = None) -> str:
    """
    根据数据类型自动建议图表类型。

    这个函数被放入执行命名空间，LLM 生成的代码可以调用它。

    Returns:
        建议的图表类型名称
    """
    if y_col is None:
        # 单列
        if df[x_col].dtype in ("object", "category", "string"):
            n_unique = df[x_col].nunique()
            if n_unique <= 10:
                return "pie"
            return "bar_h"
        elif pd.api.types.is_datetime64_any_dtype(df[x_col]):
            return "line"
        else:
            return "histogram"
    else:
        # 双列
        x_is_cat = df[x_col].dtype in ("object", "category", "string")
        y_is_cat = df[y_col].dtype in ("object", "category", "string")
        x_is_dt = pd.api.types.is_datetime64_any_dtype(df[x_col])
        y_is_num = pd.api.types.is_numeric_dtype(df[y_col])

        if x_is_cat and y_is_num:
            return "bar"
        elif x_is_dt and y_is_num:
            return "line"
        elif y_is_num and not y_is_cat:
            return "scatter"
        elif x_is_cat and y_is_cat:
            return "heatmap"
        else:
            return "bar"


def create_styled_bar(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str = "",
    top_n: int = 10,
    horizontal: bool = False,
) -> "plotly.graph_objects.Figure":
    """创建样式化的柱状图。"""
    import plotly.express as px

    data = df.sort_values(y, ascending=(not horizontal))
    if top_n and len(data) > top_n:
        data = data.head(top_n) if horizontal else data.tail(top_n)

    if horizontal:
        fig = px.bar(
            data, x=y, y=x,
            title=title or f"{y} by {x}",
            color=x,
            color_discrete_sequence=CHART_COLORS,
            orientation="h",
        )
    else:
        fig = px.bar(
            data, x=x, y=y,
            title=title or f"{y} per {x}",
            color=x if len(data[x].unique()) <= 20 else None,
            color_discrete_sequence=CHART_COLORS,
        )

    fig.update_layout(
        template="plotly_white",
        title_x=0.5,
        showlegend=False,
    )
    return fig


def create_styled_line(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str = "",
    group: str = None,
) -> "plotly.graph_objects.Figure":
    """创建样式化的折线图。"""
    import plotly.express as px

    if group:
        fig = px.line(
            df, x=x, y=y, color=group,
            title=title or f"{y} trend by {group}",
            markers=True,
            color_discrete_sequence=CHART_COLORS,
        )
    else:
        fig = px.line(
            df, x=x, y=y,
            title=title or f"{y} trend",
            markers=True,
            color_discrete_sequence=CHART_COLORS,
        )

    fig.update_layout(
        template="plotly_white",
        title_x=0.5,
    )
    return fig


def create_styled_pie(
    df: pd.DataFrame,
    names: str,
    values: str,
    title: str = "",
) -> "plotly.graph_objects.Figure":
    """创建样式化的饼图。"""
    import plotly.express as px

    fig = px.pie(
        df, names=names, values=values,
        title=title or f"{values} distribution",
        color_discrete_sequence=CHART_COLORS,
    )
    fig.update_layout(
        template="plotly_white",
        title_x=0.5,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig
