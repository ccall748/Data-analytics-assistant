"""
数据洞察引擎 — 本地计算模块

上传数据后自动运行全套统计分析，不依赖 LLM：
- 缺失值分析、异常值检测、相关性发现
- 分布形态判断、类别失衡评估、时间模式检测
- 重复检测、常量列识别、综合质量评分

所有计算在本地完成，零隐私泄露，毫秒级响应。
"""

import pandas as pd
import numpy as np
from scipy import stats as scipy_stats
from typing import Optional
from collections import Counter

from config import HEALTH_CHECK


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def run_health_check(df: pd.DataFrame, profile: dict) -> dict:
    """
    运行全套数据体检，返回结构化发现结果。

    Args:
        df: 已加载的 DataFrame
        profile: data_loader.profile_dataframe() 的返回结果

    Returns:
        {
            "quality_score": {...},
            "findings": [...],           # 所有发现（带严重等级和分类）
            "missing_analysis": {...},
            "outliers": {...},
            "correlations": {...},
            "distributions": {...},
            "imbalances": {...},
            "time_patterns": {...},
            "duplicates": {...},
            "constant_columns": {...},
        }
    """
    rows, cols = df.shape

    # 各维度分析
    missing = _analyze_missing(df, profile)
    outliers = _detect_outliers(df, profile)
    correlations = _find_correlations(df, profile)
    distributions = _analyze_distributions(df, profile)
    imbalances = _check_imbalance(df, profile)
    time_patterns = _detect_time_patterns(df, profile)
    duplicates = _check_duplicates(df)
    constant_cols = _find_constant_columns(df)

    # 汇总所有发现
    findings = []
    findings.extend(missing.get("findings", []))
    findings.extend(outliers.get("findings", []))
    findings.extend(correlations.get("findings", []))
    findings.extend(distributions.get("findings", []))
    findings.extend(imbalances.get("findings", []))
    findings.extend(time_patterns.get("findings", []))
    findings.extend(duplicates.get("findings", []))
    findings.extend(constant_cols.get("findings", []))

    # 综合质量评分
    quality_score = _compute_quality_score(
        findings=findings,
        missing=missing,
        outliers=outliers,
        duplicates=duplicates,
        constant_cols=constant_cols,
        profile=profile,
    )

    # 按严重程度排序发现
    severity_order = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: severity_order.get(f.get("severity", "low"), 3))

    return {
        "quality_score": quality_score,
        "findings": findings,
        "findings_count": len(findings),
        "high_severity_count": sum(1 for f in findings if f.get("severity") == "high"),
        "medium_severity_count": sum(1 for f in findings if f.get("severity") == "medium"),
        "low_severity_count": sum(1 for f in findings if f.get("severity") == "low"),
        "missing_analysis": missing,
        "outliers": outliers,
        "correlations": correlations,
        "distributions": distributions,
        "imbalances": imbalances,
        "time_patterns": time_patterns,
        "duplicates": duplicates,
        "constant_columns": constant_cols,
    }


def run_multi_health_check(
    dfs: dict[str, pd.DataFrame],
    profiles: dict,
) -> dict:
    """
    对多张表各自运行体检，汇总结果。

    Args:
        dfs: {表名: DataFrame} 字典
        profiles: profile_multi_dataframe() 的返回值

    Returns:
        {
            "per_table": {表名: health_check_result, ...},
            "total_findings": 总发现数,
            "avg_quality_score": 平均质量分,
        }
    """
    tables = profiles.get("tables", {})
    per_table = {}
    all_findings = []
    total_quality = 0

    for name, df in dfs.items():
        table_profile = tables.get(name, profile_dataframe(df))
        health = run_health_check(df, table_profile)
        per_table[name] = health
        all_findings.extend(health.get("findings", []))
        total_quality += health.get("quality_score", {}).get("total", 0)

    table_count = len(dfs) if dfs else 1
    avg_quality = round(total_quality / table_count) if table_count > 0 else 0

    return {
        "per_table": per_table,
        "total_findings": len(all_findings),
        "avg_quality_score": avg_quality,
        # 合并所有发现（带表名前缀）
        "findings": [
            {**f, "title": f"[{name}] {f.get('title', '')}"}
            for name, health in per_table.items()
            for f in health.get("findings", [])
        ],
        "quality_score": {
            "total": avg_quality,
            "grade": "优秀" if avg_quality >= 85 else ("良好" if avg_quality >= 65 else ("一般" if avg_quality >= 45 else "较差")),
            "dimensions": {},
        },
    }


def profile_dataframe(df: pd.DataFrame) -> dict:
    """导入 data_loader 的 profile_dataframe（避免循环导入）。"""
    from modules.data_loader import profile_dataframe as _profile
    return _profile(df)


# ═══════════════════════════════════════════════════════════════
# 1. 缺失值分析
# ═══════════════════════════════════════════════════════════════

def _analyze_missing(df: pd.DataFrame, profile: dict) -> dict:
    """分析缺失值模式，标记高缺失率列并提供填充建议。"""
    rows = len(df)
    if rows == 0:
        return {"columns_with_missing": [], "findings": []}

    threshold = HEALTH_CHECK["missing_high_threshold"]
    columns_analysis = []
    findings = []

    for col_info in profile["columns"]:
        col_name = col_info["name"]
        null_count = col_info["null_count"]
        null_pct = col_info["null_pct"] / 100.0  # profile 里是百分比数字

        if null_count == 0:
            continue

        dtype = col_info["dtype"]

        # 确定严重程度
        if null_pct >= threshold:
            severity = "high"
            suggestion = f"缺失率较高（{null_pct:.1%}），建议考虑：①分析缺失原因是否与业务逻辑相关；②尝试填充（均值/中位数/众数）或建模预测缺失值；③若缺失随机且比例过高，可考虑删除该列"
        elif null_pct >= 0.1:
            severity = "medium"
            suggestion = f"缺失率中等（{null_pct:.1%}），建议根据业务含义选择合适的填充策略"
        else:
            severity = "low"
            suggestion = f"缺失率较低（{null_pct:.1%}），可直接删除缺失行或用均值/众数填充"

        # 填充方法建议
        if "int" in dtype or "float" in dtype:
            fill_method = "均值、中位数填充，或使用插值法"
        else:
            fill_method = "众数填充，或标记为「未知」类别"

        analysis = {
            "column": col_name,
            "dtype": dtype,
            "null_count": null_count,
            "null_pct": round(null_pct, 4),
            "severity": severity,
            "fill_method": fill_method,
        }
        columns_analysis.append(analysis)

        findings.append({
            "category": "missing",
            "severity": severity,
            "title": f"「{col_name}」存在缺失值",
            "detail": f"缺失 {null_count} 行（{null_pct:.1%}）。{suggestion}",
            "column": col_name,
        })

    return {
        "columns_with_missing": columns_analysis,
        "total_missing_cells": profile.get("missing_total", 0),
        "total_missing_pct": profile.get("missing_pct", 0) / 100.0,
        "findings": findings,
    }


# ═══════════════════════════════════════════════════════════════
# 2. 异常值检测
# ═══════════════════════════════════════════════════════════════

def _detect_outliers(df: pd.DataFrame, profile: dict) -> dict:
    """使用 IQR 方法检测数值列中的异常值。"""
    numeric_cols = profile.get("numeric_columns", [])
    if not numeric_cols:
        return {"outlier_columns": [], "findings": []}

    threshold = HEALTH_CHECK["outlier_threshold"]
    max_cols = HEALTH_CHECK["max_outlier_columns"]
    findings = []
    outlier_columns = []

    for col_name in numeric_cols[:max_cols]:
        col = df[col_name].dropna()
        if len(col) < 10:
            continue

        Q1 = col.quantile(0.25)
        Q3 = col.quantile(0.75)
        IQR = Q3 - Q1

        if IQR == 0:
            continue  # 常量列，已在别处报告

        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR

        outlier_mask = (col < lower_bound) | (col > upper_bound)
        outlier_count = outlier_mask.sum()
        outlier_pct = outlier_count / len(col)

        if outlier_count == 0:
            continue

        # 极端异常值（>3倍 IQR）
        extreme_lower = Q1 - 3.0 * IQR
        extreme_upper = Q3 + 3.0 * IQR
        extreme_mask = (col < extreme_lower) | (col > extreme_upper)
        extreme_count = extreme_mask.sum()

        # 严重程度
        if outlier_pct >= 0.1:
            severity = "high"
        elif outlier_pct >= 0.03:
            severity = "medium"
        else:
            severity = "low"

        column_result = {
            "column": col_name,
            "outlier_count": int(outlier_count),
            "outlier_pct": round(outlier_pct, 4),
            "extreme_count": int(extreme_count),
            "lower_bound": round(float(lower_bound), 2),
            "upper_bound": round(float(upper_bound), 2),
            "severity": severity,
        }
        outlier_columns.append(column_result)

        findings.append({
            "category": "outlier",
            "severity": severity,
            "title": f"「{col_name}」检测到 {outlier_count} 个异常值",
            "detail": (
                f"{outlier_count} 个数据点（{outlier_pct:.1%}）超出 "
                f"[{lower_bound:.2f}, {upper_bound:.2f}] 范围，"
                f"其中 {extreme_count} 个为极端异常值。"
                f"建议使用箱线图可视化，并结合业务背景判断是否需要处理。"
            ),
            "column": col_name,
            "outlier_count": int(outlier_count),
        })

    return {
        "outlier_columns": outlier_columns,
        "total_outlier_columns": len(outlier_columns),
        "findings": findings,
    }


# ═══════════════════════════════════════════════════════════════
# 3. 相关性发现
# ═══════════════════════════════════════════════════════════════

def _find_correlations(df: pd.DataFrame, profile: dict) -> dict:
    """发现高相关性的数值变量对。"""
    numeric_cols = profile.get("numeric_columns", [])
    if len(numeric_cols) < 2:
        return {"high_corr_pairs": [], "findings": []}

    threshold = HEALTH_CHECK["correlation_threshold"]
    max_pairs = HEALTH_CHECK["max_correlation_pairs"]

    try:
        corr_matrix = df[numeric_cols].corr()
    except Exception:
        return {"high_corr_pairs": [], "findings": []}

    findings = []
    high_corr_pairs = []
    seen = set()

    for i, col1 in enumerate(numeric_cols):
        for col2 in numeric_cols[i + 1:]:
            r = corr_matrix.loc[col1, col2]
            if pd.isna(r):
                continue

            abs_r = abs(r)
            if abs_r < threshold:
                continue

            pair_key = tuple(sorted([col1, col2]))
            if pair_key in seen:
                continue
            seen.add(pair_key)

            # 方向
            if r > 0.9:
                direction = "极强正相关"
                severity = "medium"
            elif r > 0.7:
                direction = "强正相关"
                severity = "medium"
            elif r < -0.9:
                direction = "极强负相关"
                severity = "medium"
            elif r < -0.7:
                direction = "强负相关"
                severity = "medium"
            else:
                direction = "中等相关"
                severity = "low"

            high_corr_pairs.append({
                "col1": col1,
                "col2": col2,
                "correlation": round(r, 4),
                "abs_correlation": round(abs_r, 4),
                "direction": direction,
            })

    # 按相关系数绝对值降序
    high_corr_pairs.sort(key=lambda x: x["abs_correlation"], reverse=True)
    high_corr_pairs = high_corr_pairs[:max_pairs]

    for pair in high_corr_pairs:
        r_val = pair["correlation"]
        findings.append({
            "category": "correlation",
            "severity": pair.get("severity", "low") if abs(r_val) > 0.9 else "low",
            "title": f"「{pair['col1']}」与「{pair['col2']}」{pair['direction']}",
            "detail": (
                f"相关系数 r = {r_val:.3f}。"
                f"这两个变量可能存在共线性，在建模时建议只保留其中一个，"
                f"或用 PCA 降维。建议使用散点图进一步观察两者关系。"
            ),
            "col1": pair["col1"],
            "col2": pair["col2"],
            "correlation": r_val,
        })

    return {
        "high_corr_pairs": high_corr_pairs,
        "total_pairs": len(high_corr_pairs),
        "findings": findings,
    }


# ═══════════════════════════════════════════════════════════════
# 4. 分布形态分析
# ═══════════════════════════════════════════════════════════════

def _analyze_distributions(df: pd.DataFrame, profile: dict) -> dict:
    """分析数值列的分布形态：偏度、峰度、正态性判断。"""
    numeric_cols = profile.get("numeric_columns", [])
    if not numeric_cols:
        return {"distribution_analysis": [], "findings": []}

    skew_threshold = HEALTH_CHECK["skewness_threshold"]
    findings = []
    distributions = []

    for col_name in numeric_cols:
        col = df[col_name].dropna()
        if len(col) < 10:
            continue

        skewness = float(col.skew())
        kurtosis = float(col.kurtosis())

        # 偏度判断
        if abs(skewness) < skew_threshold:
            skew_label = "近似对称"
        elif skewness > skew_threshold:
            skew_label = "右偏（长尾在右侧）"
        else:
            skew_label = "左偏（长尾在左侧）"

        # 峰度判断（以正态分布峰度≈0 为基准，pandas kurtosis 是 excess kurtosis）
        if abs(kurtosis) < 1:
            kurt_label = "接近正态峰度"
        elif kurtosis > 1:
            kurt_label = "尖峰（数据聚集在均值附近，可能有厚尾）"
        else:
            kurt_label = "平峰（数据较分散）"

        # 严重程度
        if abs(skewness) > 2.0:
            severity = "medium"
        elif abs(skewness) > skew_threshold:
            severity = "low"
        else:
            severity = "low"

        # 正态性检验（Shapiro-Wilk，适用于小样本或采样）
        normality_checked = False
        is_normal = None
        if 3 <= len(col) <= 5000:
            try:
                # 对大样本采样
                sample = col if len(col) <= 5000 else col.sample(5000, random_state=42)
                stat, p_value = scipy_stats.shapiro(sample)
                is_normal = p_value > 0.05
                normality_checked = True
            except Exception:
                pass

        dist_info = {
            "column": col_name,
            "skewness": round(skewness, 4),
            "kurtosis": round(kurtosis, 4),
            "skew_label": skew_label,
            "kurt_label": kurt_label,
            "is_normal": is_normal,
            "severity": severity,
        }
        distributions.append(dist_info)

        # 只对有明显偏态或尖峰分布的列生成发现
        if abs(skewness) > skew_threshold or abs(kurtosis) > 2:
            chart_suggestion = "直方图 + 核密度曲线"
            if abs(skewness) > skew_threshold:
                chart_suggestion += "，建议对数据做 log/sqrt 变换后再分析"

            findings.append({
                "category": "distribution",
                "severity": severity,
                "title": f"「{col_name}」呈{skew_label}分布",
                "detail": (
                    f"偏度 = {skewness:.2f}，峰度 = {kurtosis:.2f}。"
                    f"数据{skew_label}分布，{kurt_label}。{chart_suggestion}。"
                ),
                "column": col_name,
                "skewness": skewness,
            })

    return {
        "distribution_analysis": distributions,
        "findings": findings,
    }


# ═══════════════════════════════════════════════════════════════
# 5. 类别失衡评估
# ═══════════════════════════════════════════════════════════════

def _check_imbalance(df: pd.DataFrame, profile: dict) -> dict:
    """检查分类列/对象列的类别分布是否严重失衡。"""
    imbalance_threshold = HEALTH_CHECK["imbalance_threshold"]
    findings = []
    imbalances = []

    for col_info in profile["columns"]:
        col_name = col_info["name"]
        dtype = col_info["dtype"]

        # 跳过数值列和自己明显不是分类的列
        if "int" in dtype or "float" in dtype:
            continue
        if col_info["unique_count"] < 2:
            continue
        if col_info["unique_count"] > 100:
            continue  # 可能是高基数列（如 ID），跳过

        col = df[col_name].dropna()
        if len(col) == 0:
            continue

        value_counts = col.value_counts()
        total = len(col)
        top_value = value_counts.index[0]
        top_count = int(value_counts.iloc[0])
        top_pct = top_count / total

        if top_pct < imbalance_threshold:
            continue

        # 严重程度
        if top_pct >= 0.95:
            severity = "high"
        elif top_pct >= 0.85:
            severity = "medium"
        else:
            severity = "low"

        # 类别数量
        n_categories = len(value_counts)

        imbalance_info = {
            "column": col_name,
            "top_value": str(top_value),
            "top_count": top_count,
            "top_pct": round(top_pct, 4),
            "total_categories": n_categories,
            "severity": severity,
        }
        imbalances.append(imbalance_info)

        findings.append({
            "category": "imbalance",
            "severity": severity,
            "title": f"「{col_name}」类别分布严重失衡",
            "detail": (
                f"共 {n_categories} 个类别，最大的类别「{top_value}」占比 {top_pct:.1%}。"
                f"这种不均衡可能导致分析结果偏向主导类别。"
                f"建议：①按类别分层分析；②对少数类别单独关注；"
                f"③在建模时使用过采样/欠采样或类别权重。"
            ),
            "column": col_name,
            "dominant_value": str(top_value),
            "dominant_pct": round(top_pct, 4),
        })

    return {
        "imbalanced_columns": imbalances,
        "total_imbalanced": len(imbalances),
        "findings": findings,
    }


# ═══════════════════════════════════════════════════════════════
# 6. 时间模式检测
# ═══════════════════════════════════════════════════════════════

def _detect_time_patterns(df: pd.DataFrame, profile: dict) -> dict:
    """自动检测日期列并分析时间模式。"""
    findings = []
    date_columns = []

    # 1) 按数据类型查找 datetime 列
    datetime_cols = df.select_dtypes(include=["datetime64", "datetime64[ns]"]).columns.tolist()

    # 2) 尝试解析 object 类型中可能是日期的列
    for col_info in profile["columns"]:
        col_name = col_info["name"]
        if col_name in datetime_cols:
            continue
        # 列名包含日期关键词
        date_keywords = ["日期", "时间", "date", "time", "日期", "年", "月", "日", "月份", "年份"]
        if any(kw in col_name.lower() for kw in date_keywords):
            try:
                parsed = pd.to_datetime(df[col_name], errors="coerce")
                valid_pct = parsed.notna().sum() / len(df) if len(df) > 0 else 0
                if valid_pct > 0.5:
                    datetime_cols.append(col_name)
                    df = df.copy()
                    df[col_name + "_parsed"] = parsed
            except Exception:
                pass

    if not datetime_cols:
        return {"date_columns": [], "findings": []}

    for col_name in datetime_cols:
        # 获取日期序列
        if col_name in df.select_dtypes(include=["datetime64", "datetime64[ns]"]).columns:
            date_series = df[col_name]
        elif col_name + "_parsed" in df.columns:
            date_series = df[col_name + "_parsed"]
        else:
            continue

        date_series = date_series.dropna()
        if len(date_series) < 3:
            continue

        date_min = date_series.min()
        date_max = date_series.max()
        date_range_days = (date_max - date_min).days
        unique_dates = date_series.nunique()

        # 推测时间粒度
        if unique_dates == 1:
            granularity = "单日"
        elif date_range_days <= 31:
            granularity = "日级"
        elif date_range_days <= 366:
            granularity = "月度"
        else:
            granularity = "年度/跨年"

        # 完整性检查：是否有缺失的月份/日期
        completeness = unique_dates / max(date_range_days + 1, 1)

        date_info = {
            "column": col_name,
            "min_date": str(date_min.date()),
            "max_date": str(date_max.date()),
            "range_days": date_range_days,
            "unique_dates": int(unique_dates),
            "granularity": granularity,
            "completeness": round(min(completeness, 1.0), 4),
        }
        date_columns.append(date_info)

        # 生成发现
        if date_range_days >= 30 and unique_dates >= 5:
            findings.append({
                "category": "time_pattern",
                "severity": "low",
                "title": f"检测到时间列「{col_name}」，可进行趋势分析",
                "detail": (
                    f"时间跨度：{date_min.date()} 至 {date_max.date()}（{date_range_days} 天），"
                    f"共 {unique_dates} 个不同日期，粒度：{granularity}。"
                    f"建议按时间聚合后分析趋势、季节性，或进行同比环比对比。"
                ),
                "column": col_name,
                "date_range_days": date_range_days,
            })

        # 日期缺失提醒
        if completeness < 0.8 and date_range_days > 30:
            findings.append({
                "category": "time_pattern",
                "severity": "medium",
                "title": f"日期列「{col_name}」可能存在时间断点",
                "detail": (
                    f"日期覆盖 {date_range_days} 天，但仅有 {unique_dates} 个不同日期，"
                    f"完整度 {completeness:.1%}。可能存在时间断点，分析趋势时需注意。"
                ),
                "column": col_name,
            })

    return {
        "date_columns": date_columns,
        "has_time_data": len(date_columns) > 0,
        "findings": findings,
    }


# ═══════════════════════════════════════════════════════════════
# 7. 重复检测
# ═══════════════════════════════════════════════════════════════

def _check_duplicates(df: pd.DataFrame) -> dict:
    """检测重复行。"""
    total_rows = len(df)
    if total_rows == 0:
        return {"duplicate_count": 0, "findings": []}

    # 完全重复行
    dup_count = int(df.duplicated().sum())
    dup_pct = dup_count / total_rows

    findings = []
    if dup_count > 0:
        severity = "high" if dup_pct >= 0.1 else ("medium" if dup_pct >= 0.03 else "low")
        findings.append({
            "category": "duplicate",
            "severity": severity,
            "title": f"检测到 {dup_count} 行完全重复数据",
            "detail": (
                f"完全重复行占比 {dup_pct:.1%}。"
                f"建议使用 df.drop_duplicates() 去除重复行，"
                f"并检查数据采集流程是否存在重复录入问题。"
            ),
            "duplicate_count": dup_count,
        })

    # 近重复检测（部分列相同）
    # 只在列数较多且行数不太多时运行
    if total_rows <= 50000 and len(df.columns) >= 2:
        try:
            # 检查是否可能存在 ID 列导致"伪重复"
            for col in df.columns:
                unique_pct = df[col].nunique() / total_rows
                if unique_pct > 0.95 and unique_pct > 0.99:
                    # 接近每行唯一的列，可能是 ID
                    pass  # 不特别报告，太常见
        except Exception:
            pass

    return {
        "duplicate_count": dup_count,
        "duplicate_pct": round(dup_pct, 4),
        "has_duplicates": dup_count > 0,
        "findings": findings,
    }


# ═══════════════════════════════════════════════════════════════
# 8. 常量列检测
# ═══════════════════════════════════════════════════════════════

def _find_constant_columns(df: pd.DataFrame) -> dict:
    """检测常量列（唯一值只有1个的列）和低信息列。"""
    findings = []
    constant_cols = []
    low_variance_cols = []

    for col_name in df.columns:
        unique_count = df[col_name].nunique(dropna=True)

        if unique_count == 0:
            constant_cols.append({
                "column": col_name,
                "reason": "全为空值",
            })
            findings.append({
                "category": "constant_column",
                "severity": "high",
                "title": f"「{col_name}」全为空值",
                "detail": "该列所有值均为空，不包含任何信息，建议直接删除。",
                "column": col_name,
            })
        elif unique_count == 1:
            val = df[col_name].dropna().iloc[0] if df[col_name].dropna().shape[0] > 0 else "N/A"
            constant_cols.append({
                "column": col_name,
                "value": str(val),
                "reason": f"唯一值为「{val}」",
            })
            findings.append({
                "category": "constant_column",
                "severity": "high",
                "title": f"「{col_name}」为常量列",
                "detail": f"该列所有非空值均为「{val}」，不提供分析价值，建议在分析前排除此列。",
                "column": col_name,
            })
        elif unique_count == 2 and len(df) > 50:
            # 二值列，可能是标志位
            vals = df[col_name].dropna().unique()
            if df[col_name].value_counts().min() / len(df) < 0.01:
                low_variance_cols.append({
                    "column": col_name,
                    "values": [str(v) for v in vals],
                    "reason": "其中一个值占比 <1%",
                })

    for lv in low_variance_cols:
        findings.append({
            "category": "constant_column",
            "severity": "low",
            "title": f"「{lv['column']}」分布极度不均",
            "detail": f"该列仅有两个值，但其中一个占比不到 1%，几乎等同于常量列。",
            "column": lv["column"],
        })

    return {
        "constant_columns": constant_cols,
        "low_variance_columns": low_variance_cols,
        "total_constant": len(constant_cols),
        "findings": findings,
    }


# ═══════════════════════════════════════════════════════════════
# 9. 综合质量评分
# ═══════════════════════════════════════════════════════════════

def _compute_quality_score(
    findings: list,
    missing: dict,
    outliers: dict,
    duplicates: dict,
    constant_cols: dict,
    profile: dict,
) -> dict:
    """
    综合多个维度计算数据质量评分（0-100）。

    维度：
    - 完整性（40%）：缺失值越少分越高
    - 一致性（25%）：重复行越少分越高
    - 可用性（25%）：异常值、常量列越少分越高
    - 多样性（10%）：类别失衡越少分越高
    """
    rows, cols = profile["shape"]

    # ── 完整性评分（40分满分） ──
    missing_pct = missing.get("total_missing_pct", 0)
    if missing_pct == 0:
        completeness = 40
    elif missing_pct <= 0.05:
        completeness = 35
    elif missing_pct <= 0.15:
        completeness = 28
    elif missing_pct <= 0.30:
        completeness = 18
    else:
        completeness = max(0, 40 - missing_pct * 60)

    # ── 一致性评分（25分满分） ──
    dup_pct = duplicates.get("duplicate_pct", 0)
    if dup_pct == 0:
        consistency = 25
    elif dup_pct <= 0.03:
        consistency = 20
    elif dup_pct <= 0.10:
        consistency = 14
    else:
        consistency = max(0, 25 - dup_pct * 80)

    # ── 可用性评分（25分满分） ──
    usability = 25
    # 常量列扣分
    const_count = constant_cols.get("total_constant", 0)
    if cols > 0:
        usability -= min(15, const_count / cols * 30)
    # 异常值扣分
    outlier_cols = len(outliers.get("outlier_columns", []))
    high_outlier_count = sum(
        1 for o in outliers.get("outlier_columns", [])
        if o.get("severity") == "high"
    )
    usability -= min(10, high_outlier_count * 3 + (outlier_cols - high_outlier_count) * 1)

    usability = max(0, usability)

    # ── 多样性评分（10分满分） ──
    diversity = 10
    high_imbalance = sum(
        1 for f in findings
        if f.get("category") == "imbalance" and f.get("severity") in ("high", "medium")
    )
    diversity -= min(8, high_imbalance * 4)

    diversity = max(0, diversity)

    total = completeness + consistency + usability + diversity
    total = max(0, min(100, round(total)))

    # 等级
    if total >= 85:
        grade = "优秀"
        grade_color = "#10987A"
    elif total >= 65:
        grade = "良好"
        grade_color = "#4F3CC5"
    elif total >= 45:
        grade = "一般"
        grade_color = "#D97706"
    else:
        grade = "较差"
        grade_color = "#E0557A"

    return {
        "total": total,
        "grade": grade,
        "grade_color": grade_color,
        "dimensions": {
            "completeness": round(completeness),
            "consistency": round(consistency),
            "usability": round(usability),
            "diversity": round(diversity),
        },
    }
