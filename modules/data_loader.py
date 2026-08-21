"""
数据处理模块 - CSV 上传、编码检测、数据概览

负责接收用户上传的 CSV 文件，自动检测编码（解决中文乱码问题），
解析数据，并生成数据概况供 AI 分析和前端展示。
"""
import io
import chardet
import pandas as pd
import numpy as np
from typing import Optional, Tuple, Any
from pathlib import Path

from config import MAX_FILE_SIZE_MB, MAX_PROFILE_ROWS, CHUNK_SIZE


def detect_encoding(file_bytes: bytes, sample_size: int = 100000) -> Tuple[str, float]:
    """
    检测文件编码。

    Args:
        file_bytes: 文件的原始字节数据
        sample_size: 用于检测的采样大小

    Returns:
        (编码名称, 置信度) 如 ("utf-8", 0.99) 或 ("GB2312", 0.85)
    """
    sample = file_bytes[:sample_size]
    result = chardet.detect(sample)
    encoding = result.get("encoding", "utf-8")
    confidence = result.get("confidence", 0.0)

    # 标准化编码名称
    if encoding and encoding.upper() in ("GB2312", "GBK", "GB18030"):
        encoding = "gbk"  # GBK 兼容 GB2312 和 GB18030
    elif encoding and encoding.upper() == "UTF-8-SIG":
        encoding = "utf-8-sig"
    elif encoding:
        encoding = encoding.lower()

    return encoding, confidence


def load_csv(
    file_bytes: bytes,
    encoding: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    加载 CSV 文件为 DataFrame。

    自动检测编码，使用多种 fallback 策略确保中文 CSV 能被正确读取。

    Args:
        file_bytes: CSV 文件字节数据
        encoding: 强制指定编码（为 None 则自动检测）
        max_rows: 最大读取行数

    Returns:
        pandas DataFrame

    Raises:
        ValueError: 无法解析文件时抛出
    """
    # 检查文件大小
    file_size_mb = len(file_bytes) / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"文件大小 ({file_size_mb:.1f} MB) 超过限制 ({MAX_FILE_SIZE_MB} MB)。\n"
            f"请上传较小的文件，或对数据进行采样后再上传。"
        )

    # 编码检测与 fallback 链
    if encoding is None:
        detected_enc, confidence = detect_encoding(file_bytes)
        # 按优先级排列的编码列表
        encodings_to_try = [detected_enc]
        # 添加常见的中文编码作为 fallback
        for fallback in ["utf-8", "utf-8-sig", "gbk", "gb18030", "latin-1"]:
            if fallback not in encodings_to_try:
                encodings_to_try.append(fallback)
    else:
        encodings_to_try = [encoding]

    last_error = None
    for enc in encodings_to_try:
        try:
            df = pd.read_csv(
                io.BytesIO(file_bytes),
                encoding=enc,
                nrows=max_rows,
                # 跳过可能的空行
                skip_blank_lines=True,
            )
            # 成功读取，记录实际使用的编码
            df.attrs["encoding"] = enc
            return df
        except (UnicodeDecodeError, UnicodeError) as e:
            last_error = e
            continue
        except Exception as e:
            last_error = e
            continue

    # 所有编码都失败了
    raise ValueError(
        f"无法解析此 CSV 文件，已尝试编码：{', '.join(encodings_to_try)}。\n"
        f"最后错误：{last_error}\n"
        f"请确认文件是否为有效的 CSV 格式，或尝试在侧边栏手动指定编码。"
    )


def profile_dataframe(df: pd.DataFrame) -> dict:
    """
    生成 DataFrame 的数据概况。

    返回一个包含数据摘要信息的字典，用于：
    1. 前端"数据预览"标签页展示
    2. 发送给 LLM 作为分析上下文

    Args:
        df: pandas DataFrame

    Returns:
        数据概况字典，包含：
        - shape: (行数, 列数)
        - columns: 列信息列表
        - summary_stats: 数值列的统计描述
        - missing_summary: 缺失值总体情况
        - memory_mb: 内存占用
    """
    rows, cols = df.shape

    # 每列信息
    columns_info = []
    for col_name in df.columns:
        col = df[col_name]
        dtype = str(col.dtype)
        null_count = int(col.isna().sum())
        null_pct = round(null_count / rows * 100, 2) if rows > 0 else 0
        unique_count = int(col.nunique())

        # 采样一些示例值
        sample_vals = (
            col.dropna()
            .head(5)
            .astype(str)
            .tolist()
        )

        columns_info.append({
            "name": str(col_name),
            "dtype": dtype,
            "null_count": null_count,
            "null_pct": null_pct,
            "unique_count": unique_count,
            "sample_values": sample_vals,
        })

    # 数值列统计
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    summary_stats = None
    if numeric_cols:
        try:
            stats_df = df[numeric_cols].describe()
            summary_stats = stats_df.round(2).to_dict()
        except Exception:
            summary_stats = None

    # 缺失值汇总
    total_missing = int(df.isna().sum().sum())
    missing_pct = round(total_missing / (rows * cols) * 100, 2) if rows * cols > 0 else 0

    # 内存占用
    memory_mb = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)

    return {
        "shape": (rows, cols),
        "rows": rows,
        "cols": cols,
        "columns": columns_info,
        "numeric_columns": numeric_cols,
        "summary_stats": summary_stats,
        "missing_total": total_missing,
        "missing_pct": missing_pct,
        "memory_mb": memory_mb,
        "encoding": df.attrs.get("encoding", "unknown"),
        "file_size_mb": None,  # 由调用方设置
    }


def profile_large_csv(file_bytes: bytes, encoding: str) -> dict:
    """
    对超大 CSV 文件进行分块分析（不全部加载到内存）。

    用于超过 MAX_PROFILE_ROWS 行的大文件，只读取前 N 行做采样分析。
    """
    sample_df = load_csv(file_bytes, encoding=encoding, max_rows=MAX_PROFILE_ROWS)
    profile = profile_dataframe(sample_df)
    profile["is_sample"] = True
    profile["sample_rows"] = MAX_PROFILE_ROWS
    return profile


def get_column_examples(df: pd.DataFrame, col: str, n: int = 5) -> list:
    """获取某列的非空示例值列表。"""
    if col not in df.columns:
        return []
    return df[col].dropna().head(n).astype(str).tolist()


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    清理列名：去除 BOM 字符、首尾空格、星号前缀、特殊字符。
    许多 ERP/管理系统导出数据时列名带 * 前缀（如 *产品名称），
    这些前缀对分析没有意义且会导致 LLM 生成代码时列名不匹配。
    """
    new_columns = {}
    for col in df.columns:
        new_name = str(col).strip()
        # 去除 BOM 字符
        new_name = new_name.replace("﻿", "")
        # 去除星号前缀（常见于 ERP 导出）
        new_name = new_name.lstrip("*")
        # 去除首尾引号
        new_name = new_name.strip("'\"")
        new_columns[col] = new_name
    return df.rename(columns=new_columns)


def load_excel(
    file_bytes: bytes,
    sheet_name: str | int | None = 0,
) -> pd.DataFrame:
    """
    加载 Excel 文件（.xlsx / .xls）为 DataFrame。

    使用 openpyxl 引擎，支持 .xlsx 格式。
    默认读取第一个 Sheet。

    Args:
        file_bytes: Excel 文件字节数据
        sheet_name: Sheet 名称或索引（0=第一个），None=所有 Sheet

    Returns:
        pandas DataFrame（单 Sheet）或 dict[str, DataFrame]（多 Sheet）

    Raises:
        ValueError: 无法解析文件时抛出
    """
    from config import MAX_FILE_SIZE_MB

    # 文件大小检查
    file_size_mb = len(file_bytes) / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"文件大小 ({file_size_mb:.1f} MB) 超过限制 ({MAX_FILE_SIZE_MB} MB)。\n"
            f"请上传较小的文件，或对数据进行采样后再上传。"
        )

    # 获取所有 Sheet 名
    try:
        xl = pd.ExcelFile(io.BytesIO(file_bytes), engine="openpyxl")
        available_sheets = xl.sheet_names
    except Exception as e:
        raise ValueError(
            f"无法解析此 Excel 文件。\n错误：{e}\n"
            f"请确认文件是否为有效的 .xlsx 格式。"
        )

    if sheet_name is None:
        # 读取所有 Sheet
        result = {}
        for name in available_sheets:
            df = pd.read_excel(xl, sheet_name=name)
            df.attrs["encoding"] = "xlsx"
            df.attrs["sheet_name"] = name
            result[name] = df
        return result

    # 读取指定 Sheet
    df = pd.read_excel(xl, sheet_name=sheet_name)
    df.attrs["encoding"] = "xlsx"
    df.attrs["sheet_name"] = available_sheets[sheet_name] if isinstance(sheet_name, int) else sheet_name
    return df


def load_file(
    file_bytes: bytes,
    filename: str,
    encoding: str | None = None,
) -> pd.DataFrame:
    """
    统一的文件加载入口，根据扩展名自动选择 CSV 或 Excel 加载器。

    Args:
        file_bytes: 文件字节数据
        filename: 原始文件名（用于判断扩展名）
        encoding: CSV 编码（仅 CSV 模式生效）

    Returns:
        pandas DataFrame

    Raises:
        ValueError: 不支持的文件格式或解析失败
    """
    ext = Path(filename).suffix.lower()
    if ext in (".xlsx", ".xls"):
        return load_excel(file_bytes)
    else:
        # 默认走 CSV 路径（.csv, .txt, .tsv 等）
        return load_csv(file_bytes, encoding=encoding)


def suggest_join_keys(dfs: dict[str, pd.DataFrame]) -> list[dict]:
    """
    自动检测表之间的潜在关联键（JOIN key）。

    算法：
    1. 枚举所有表对
    2. 找到同名列
    3. 计算值交集占比 = 交集大小 / 较小集合大小
    4. 超过 30% 标记为潜在关联键

    Args:
        dfs: {表名: DataFrame} 字典

    Returns:
        [{"table1": "客户表", "table2": "订单表",
          "key": "customer_id", "overlap_pct": 0.85}, ...]
    """
    suggestions = []
    names = list(dfs.keys())

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            name1, name2 = names[i], names[j]
            df1, df2 = dfs[name1], dfs[name2]

            # 找出同名列
            common_cols = set(df1.columns) & set(df2.columns)
            for col in common_cols:
                # 跳过明显不是关联键的列（全部为空或类型不匹配）
                try:
                    vals1 = set(df1[col].dropna().astype(str))
                    vals2 = set(df2[col].dropna().astype(str))
                except Exception:
                    continue

                if not vals1 or not vals2:
                    continue

                intersection = vals1 & vals2
                smaller = min(len(vals1), len(vals2))
                overlap_pct = len(intersection) / smaller if smaller > 0 else 0

                # 重合度 > 30% 视为潜在关联键
                if overlap_pct >= 0.3:
                    suggestions.append({
                        "table1": name1,
                        "table2": name2,
                        "key": col,
                        "overlap_pct": round(overlap_pct, 4),
                        "shared_values": min(len(intersection), 5),
                    })

    # 按重合度降序
    suggestions.sort(key=lambda s: s["overlap_pct"], reverse=True)
    return suggestions


def profile_multi_dataframe(dfs: dict[str, pd.DataFrame]) -> dict:
    """
    生成多表数据概况。

    Args:
        dfs: {表名: DataFrame} 字典

    Returns:
        {
            "tables": {表名: {...profile...}, ...},
            "total_rows": 所有表行数之和,
            "total_cols": 所有表列数之和,
            "table_count": 表数量,
            "table_names": [表名列表],
        }
    """
    tables = {}
    total_rows = 0
    total_cols = 0

    for name, df in dfs.items():
        profile = profile_dataframe(df)
        tables[name] = profile
        total_rows += profile["rows"]
        total_cols += profile["cols"]

    return {
        "tables": tables,
        "total_rows": total_rows,
        "total_cols": total_cols,
        "table_count": len(dfs),
        "table_names": list(dfs.keys()),
    }
