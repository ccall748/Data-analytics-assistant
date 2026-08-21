"""
代码执行沙箱测试 — 重点覆盖三层防护：
1. AST 静态安全分析（危险导入/函数拦截）
2. 受限命名空间（结果捕获、单表/多表变量）
3. 超时中断
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
import pandas as pd

import modules.code_executor as ce
from modules.code_executor import (
    execute_code,
    validate_code_safety,
    build_safe_namespace,
)


@pytest.fixture(autouse=True)
def _close_figures():
    """每个测试前后清空 matplotlib 图表，避免跨用例污染。"""
    plt.close("all")
    yield
    plt.close("all")


# ── 第一层：AST 静态安全分析 ────────────────────────────
def test_safety_rejects_dangerous_imports():
    assert not validate_code_safety("import os\nos.system('ls')")[0]
    assert not validate_code_safety("import subprocess")[0]
    assert not validate_code_safety("import shutil")[0]
    assert not validate_code_safety("import requests")[0]


def test_safety_rejects_dangerous_functions():
    assert not validate_code_safety("eval('1+1')")[0]
    assert not validate_code_safety("exec('x=1')")[0]
    assert not validate_code_safety("open('/etc/passwd')")[0]
    assert not validate_code_safety("__import__('os')")[0]


def test_safety_rejects_attribute_chains():
    assert not validate_code_safety("os.remove('a.txt')")[0]
    assert not validate_code_safety("shutil.rmtree('/tmp')")[0]
    assert not validate_code_safety("sys.exit(0)")[0]


def test_safety_allows_data_science_code():
    ok, msg = validate_code_safety("import pandas as pd\nprint(df.head())")
    assert ok, msg
    ok, msg = validate_code_safety("import plotly.express as px\npx.bar(df, x='a', y='b')")
    assert ok, msg
    ok, msg = validate_code_safety("x = [1, 2, 3]\nprint(sum(x))")
    assert ok, msg


def test_execute_code_blocks_dangerous(sample_sales_df):
    result = execute_code("import os\nos.system('ls')", sample_sales_df)
    assert not result.success
    assert "安全" in result.error_message


# ── 第二层：结果捕获 ────────────────────────────────────
def test_execute_captures_stdout_and_dataframe(sample_sales_df):
    code = (
        "print('销售额均值:', df['销售额'].mean())\n"
        "top = df.sort_values('销售额', ascending=False).head(5)"
    )
    result = execute_code(code, sample_sales_df)
    assert result.success
    assert "销售额均值" in result.stdout
    assert any(isinstance(d, pd.DataFrame) for d in result.dataframes)


def test_execute_captures_plotly(sample_sales_df):
    code = "import plotly.express as px\nfig = px.histogram(df, x='销售额')"
    result = execute_code(code, sample_sales_df)
    assert result.success
    assert len(result.plotly_figures) >= 1


def test_execute_captures_matplotlib(sample_sales_df):
    code = (
        "import matplotlib.pyplot as plt\n"
        "plt.figure()\nplt.hist(df['销售额'])\nplt.title('test')"
    )
    result = execute_code(code, sample_sales_df)
    assert result.success
    assert len(result.matplotlib_figures) >= 1


def test_execute_returns_error_on_bad_code(sample_sales_df):
    result = execute_code("df['不存在的列']", sample_sales_df)
    assert not result.success
    assert result.error_message


# ── 命名空间：单表 / 多表 ───────────────────────────────
def test_single_table_namespace(sample_sales_df):
    ns = build_safe_namespace(sample_sales_df)
    assert "df" in ns          # 单表模式向后兼容
    assert "dfs" in ns


def test_multi_table_namespace(sample_sales_df):
    df2 = sample_sales_df.copy()
    ns = build_safe_namespace({"销售": sample_sales_df, "销售副本": df2})
    assert "dfs" in ns
    assert "df_销售" in ns
    assert "df_销售副本" in ns
    assert "df" not in ns       # 多表模式不提供单表 df


# ── 第三层：超时中断 ────────────────────────────────────
def test_execute_code_timeout(monkeypatch, sample_sales_df):
    monkeypatch.setattr(ce, "CODE_TIMEOUT_SECONDS", 1)
    result = execute_code("while True:\n    pass", sample_sales_df)
    assert not result.success
    assert "超时" in result.error_message
