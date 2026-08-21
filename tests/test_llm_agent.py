"""
LLM Agent 模块测试 — 覆盖纯函数（无需真实 API 调用）：
- 代码块提取
- 对话消息构建
"""
from modules.llm_agent import extract_code_from_response, build_conversation_messages


# ── 代码块提取 ──────────────────────────────────────────
def test_extract_python_block():
    text = "下面是代码：\n```python\nimport pandas as pd\nprint(df.head())\n```"
    codes = extract_code_from_response(text)
    assert len(codes) == 1
    assert "print(df.head())" in codes[0]


def test_extract_multiple_python_blocks():
    text = "```python\nprint(1)\n```\n说明\n```python\nprint(2)\n```"
    codes = extract_code_from_response(text)
    assert len(codes) == 2


def test_extract_unlabeled_block_with_python_hints():
    text = "```\nimport pandas as pd\ndf.groupby('x').sum()\n```"
    codes = extract_code_from_response(text)
    assert len(codes) == 1


def test_extract_no_code_returns_empty():
    text = "这个数据有 6 列，分别是日期、产品、地区等。"
    assert extract_code_from_response(text) == []


# ── 对话消息构建 ────────────────────────────────────────
def test_build_messages_truncates_history():
    history = [{"role": "user", "content": f"q{i}"} for i in range(20)]
    msgs = build_conversation_messages("sys", history, "current")
    # system + 最近 12 条历史 + 当前问题 = 14 条
    assert msgs[0] == {"role": "system", "content": "sys"}
    assert len(msgs) == 14
    assert msgs[-1] == {"role": "user", "content": "current"}


def test_build_messages_small_history():
    msgs = build_conversation_messages("sys", [], "hello")
    assert len(msgs) == 2
    assert msgs[1]["role"] == "user"
