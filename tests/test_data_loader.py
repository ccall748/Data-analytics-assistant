"""
数据加载模块测试 — 编码检测 / CSV·Excel 解析 / 列名清洗 / 数据概况 / 多表关联。
"""
from pathlib import Path

import pytest
import pandas as pd

import modules.data_loader as dl
from modules.data_loader import (
    detect_encoding,
    load_csv,
    load_excel,
    clean_column_names,
    profile_dataframe,
    suggest_join_keys,
    profile_multi_dataframe,
)

ROOT = Path(__file__).resolve().parent.parent


def _read(name: str) -> bytes:
    return (ROOT / name).read_bytes()


# ── 编码检测 ────────────────────────────────────────────
def test_detect_encoding_utf8_sig():
    """真实 CSV 文件（带 BOM 的中文）应被识别为 utf-8-sig。"""
    enc, conf = detect_encoding(_read("test_sales.csv"))
    assert enc == "utf-8-sig"
    assert conf > 0.9


# ── CSV / Excel 解析 ────────────────────────────────────
def test_load_csv_real_file():
    df = load_csv(_read("test_sales.csv"))
    assert df.shape == (250, 6)
    # 列名不应包含乱码替换字符
    for col in df.columns:
        assert "�" not in col


def test_load_excel_files():
    orders = load_excel(_read("test_orders.xlsx"))
    products = load_excel(_read("test_products.xlsx"))
    assert orders.shape[0] == 313
    assert products.shape[0] == 8


# ── 列名清洗 ────────────────────────────────────────────
def test_clean_column_names():
    df = pd.DataFrame({"*产品名称": [1], " 地区 ": [2], "﻿金额": [3]})
    cleaned = clean_column_names(df)
    assert list(cleaned.columns) == ["产品名称", "地区", "金额"]


# ── 数据概况 ────────────────────────────────────────────
def test_profile_dataframe_keys(sample_sales_df):
    profile = profile_dataframe(sample_sales_df)
    for key in ["shape", "rows", "cols", "columns", "numeric_columns",
                "missing_pct", "memory_mb", "summary_stats"]:
        assert key in profile
    assert profile["rows"] == len(sample_sales_df)
    assert profile["cols"] == len(sample_sales_df.columns)


def test_profile_dataframe_counts_nulls():
    df = pd.DataFrame({"a": [1.0, None, 3.0], "b": [1, 2, 3]})
    profile = profile_dataframe(df)
    col_a = next(c for c in profile["columns"] if c["name"] == "a")
    assert col_a["null_count"] == 1


# ── 多表关联键检测 ──────────────────────────────────────
def test_suggest_join_keys_finds_product_name():
    orders = load_excel(_read("test_orders.xlsx"))
    products = load_excel(_read("test_products.xlsx"))
    suggestions = suggest_join_keys({"订单": orders, "产品": products})
    assert len(suggestions) >= 1
    assert suggestions[0]["key"] == "产品名称"
    assert suggestions[0]["overlap_pct"] >= 0.3


def test_profile_multi_dataframe():
    orders = load_excel(_read("test_orders.xlsx"))
    products = load_excel(_read("test_products.xlsx"))
    profile = profile_multi_dataframe({"订单": orders, "产品": products})
    assert profile["table_count"] == 2
    assert profile["total_rows"] == len(orders) + len(products)
    assert set(profile["tables"].keys()) == {"订单", "产品"}


# ── 边界：超大文件拒绝 ──────────────────────────────────
def test_load_csv_oversize_rejected(monkeypatch):
    monkeypatch.setattr(dl, "MAX_FILE_SIZE_MB", 1)
    big = b"a" * (2 * 1024 * 1024)
    with pytest.raises(ValueError):
        dl.load_csv(big)
