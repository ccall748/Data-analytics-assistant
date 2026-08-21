"""
数据洞察引擎测试 — 验证 8 类自动检测（缺失/异常/相关/分布/失衡/时间/重复/常量列）
与质量评分模型。
"""
import numpy as np
import pandas as pd

from modules.data_loader import profile_dataframe, profile_multi_dataframe
from modules.insight_engine import run_health_check, run_multi_health_check


def _run(df: pd.DataFrame) -> dict:
    return run_health_check(df, profile_dataframe(df))


def _has_category(health: dict, category: str) -> bool:
    return any(f.get("category") == category for f in health["findings"])


# ── 返回结构完整性 ──────────────────────────────────────
def test_health_check_returns_expected_structure(sample_sales_df):
    health = _run(sample_sales_df)
    for key in ["quality_score", "findings", "missing_analysis", "outliers",
                "correlations", "distributions", "imbalances", "time_patterns",
                "duplicates", "constant_columns"]:
        assert key in health
    assert "grade" in health["quality_score"]


# ── 8 类检测逐一验证 ────────────────────────────────────
def test_missing_detection():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, np.nan] * 20,
                       "b": range(100)})
    assert _has_category(_run(df), "missing")


def test_outlier_detection():
    rng = np.random.RandomState(0)
    vals = list(rng.normal(100, 5, 100)) + [500.0, -300.0]
    df = pd.DataFrame({"val": vals})
    assert _has_category(_run(df), "outlier")


def test_correlation_detection():
    rng = np.random.RandomState(0)
    x = rng.normal(0, 1, 200)
    y = 3 * x + rng.normal(0, 0.1, 200)
    df = pd.DataFrame({"x": x, "y": y})
    assert _has_category(_run(df), "correlation")


def test_distribution_detection():
    # 强右偏分布
    df = pd.DataFrame({"val": np.exp(np.random.RandomState(0).normal(0, 1, 500))})
    assert _has_category(_run(df), "distribution")


def test_imbalance_detection():
    cats = ["A"] * 95 + ["B"] * 3 + ["C"] * 2
    df = pd.DataFrame({"cat": cats, "val": range(100)})
    assert _has_category(_run(df), "imbalance")


def test_time_pattern_detection():
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    df = pd.DataFrame({"日期": dates, "val": np.arange(60.0)})
    assert _has_category(_run(df), "time_pattern")


def test_duplicate_detection():
    base = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 20, 30, 40, 50]})
    df = pd.concat([base, base, base], ignore_index=True)
    assert _has_category(_run(df), "duplicate")


def test_constant_column_detection():
    df = pd.DataFrame({"const": ["x"] * 50, "val": range(50)})
    assert _has_category(_run(df), "constant_column")


# ── 质量评分 ────────────────────────────────────────────
def test_quality_score_bounds(sample_sales_df):
    health = _run(sample_sales_df)
    total = health["quality_score"]["total"]
    assert 0 <= total <= 100
    # 各维度满分和为 100
    dims = health["quality_score"]["dimensions"]
    assert sum(dims.values()) == total


# ── 多表体检 ────────────────────────────────────────────
def test_multi_health_check():
    df1 = pd.DataFrame({"a": range(10)})
    df2 = pd.DataFrame({"b": range(10)})
    profiles = profile_multi_dataframe({"t1": df1, "t2": df2})
    health = run_multi_health_check({"t1": df1, "t2": df2}, profiles)
    assert len(health["per_table"]) == 2
    assert 0 <= health["quality_score"]["total"] <= 100
