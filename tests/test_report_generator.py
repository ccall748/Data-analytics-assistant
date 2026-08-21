"""
报告生成模块测试 — HTML / Markdown 生成与落盘。
"""
import pandas as pd

import modules.report_generator as rg
from modules.report_generator import (
    generate_html_report,
    generate_markdown_report,
    save_report,
)


def _profile() -> dict:
    from modules.data_loader import profile_dataframe
    df = pd.DataFrame({"产品": ["A", "B"], "销售额": [100, 200]})
    return profile_dataframe(df)


def _conversation() -> list:
    return [{
        "question": "销售额最高的是哪个？",
        "answer": "销售额最高的是 B。",
        "code": "print(df['销售额'].max())",
        "stdout": "200",
        "plotly_figures": [],
        "matplotlib_figures": [],
        "dataframes": [pd.DataFrame({"产品": ["B"], "销售额": [200]})],
        "error": "",
    }]


def test_generate_html_report():
    html = generate_html_report(_profile(), _conversation(), title="测试报告")
    assert "测试报告" in html
    assert "<html" in html.lower()


def test_generate_markdown_report():
    md = generate_markdown_report(_profile(), _conversation(), title="测试报告")
    assert "测试报告" in md
    assert "销售额最高的是哪个" in md


def test_save_report_writes_file(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "OUTPUT_DIR", tmp_path)
    path = save_report("hello", "我的报告", "md")
    assert path.exists()
    assert path.suffix == ".md"
    assert path.read_text(encoding="utf-8") == "hello"


def test_save_report_sanitizes_filename(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "OUTPUT_DIR", tmp_path)
    path = save_report("x", "报告/名<>字", "html")
    assert path.exists()
    # 非法字符被清理
    assert "/" not in path.name and "<" not in path.name and ">" not in path.name
