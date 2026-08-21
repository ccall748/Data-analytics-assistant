"""
性能基准测试 — 量化数据加载 / 数据概况 / 数据体检 / 代码执行的耗时。

运行：
    python benchmark.py

输出：
    控制台 + outputs/benchmark_result.md

口径说明：
    计时覆盖"文件字节 → 解析 → 概况 → 体检 → 代码执行"的应用内计算链路，
    不含磁盘 I/O 和 LLM 网络耗时（这两部分与运行环境强相关，不在本基准范围内）。
"""
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from modules.data_loader import load_csv, profile_dataframe
from modules.insight_engine import run_health_check
from modules.code_executor import execute_code


def make_sales_data(n: int, seed: int = 42) -> pd.DataFrame:
    """生成带真实数据质量问题的模拟销售数据。

    注入的特征（供洞察引擎检出）：
    - 相关性：销售额 = 单价 × 数量（构造强相关列）
    - 异常值：随机 3% 销售额被放大为极端值
    - 缺失值：数量列随机 5% 缺失
    - 类别失衡：地区列 50% 集中在「北京」
    """
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    products = ["笔记本", "手机", "耳机", "显示器", "键盘", "鼠标", "音箱", "平板"]

    # 类别失衡：北京占 50%，其余均分
    regions = ["北京"] * (n // 2) + rng.choice(
        ["上海", "广州", "深圳", "杭州", "成都"], n - n // 2).tolist()

    unit_price = np.round(rng.uniform(10, 5000, n), 2)
    quantity = rng.randint(1, 100, n)
    sales = np.round(unit_price * quantity, 2)

    # 注入异常值：随机 3% 销售额放大 10-50 倍
    outlier_idx = rng.choice(n, size=int(n * 0.03), replace=False)
    sales[outlier_idx] = sales[outlier_idx] * rng.uniform(10, 50, len(outlier_idx))

    # 注入缺失值：数量列随机 5% 置空
    missing_idx = rng.choice(n, size=int(n * 0.05), replace=False)
    quantity = quantity.astype(float)
    quantity[missing_idx] = np.nan

    return pd.DataFrame({
        "日期": rng.choice(dates, n),
        "产品": rng.choice(products, n),
        "地区": regions,
        "销售额": sales,
        "数量": quantity,
        "单价": unit_price,
    })


def timeit(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return time.perf_counter() - t0, result


def bench_scale(n: int) -> dict:
    print(f"  [生成] {n:,} 行数据...")
    df = make_sales_data(n)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    dt_load, loaded = timeit(load_csv, csv_bytes)
    dt_profile, profile = timeit(profile_dataframe, loaded)
    dt_health, health = timeit(run_health_check, loaded, profile)

    analysis_code = (
        "import plotly.express as px\n"
        "agg = df.groupby('地区')['销售额'].sum().reset_index()"
        ".sort_values('销售额', ascending=False)\n"
        "print(agg.to_string(index=False))\n"
        "fig = px.bar(agg, x='地区', y='销售额')\n"
    )
    dt_exec, exec_result = timeit(execute_code, analysis_code, loaded)

    return {
        "rows": n,
        "load_s": round(dt_load, 3),
        "profile_s": round(dt_profile, 3),
        "health_check_s": round(dt_health, 3),
        "code_exec_s": round(dt_exec, 3),
        "findings": len(health.get("findings", [])),
        "quality_score": health.get("quality_score", {}).get("total", 0),
    }


def main():
    scales = [10_000, 100_000, 1_000_000]

    # 预热：首次 execute_code 会触发 matplotlib/plotly 惰性初始化，先跑一次排除首调用抖动
    warm_df = make_sales_data(1000)
    execute_code("import plotly.express as px\nfig = px.histogram(df, x='销售额')", warm_df)

    results = [bench_scale(n) for n in scales]

    header = "| 数据规模 | 加载耗时 | 概况耗时 | 体检耗时 | 代码执行 | 发现数 | 质量分 |"
    sep = "|---|---|---|---|---|---|---|"
    rows = []
    for r in results:
        rows.append(
            f"| {r['rows']:,} 行 | {r['load_s']}s | {r['profile_s']}s | "
            f"{r['health_check_s']}s | {r['code_exec_s']}s | {r['findings']} | {r['quality_score']} |"
        )

    print("\n" + "=" * 72)
    print("性能基准测试结果")
    print("=" * 72)
    print(header)
    print(sep)
    for line in rows:
        print(line)

    md = "\n".join([
        "# 性能基准测试结果",
        "",
        "> 口径：计时覆盖\"文件字节 → 解析 → 概况 → 体检 → 代码执行\"的应用内链路，不含磁盘 I/O 与 LLM 网络耗时。",
        "",
        header, sep, *rows,
    ])
    out = Path(__file__).parent / "outputs" / "benchmark_result.md"
    out.write_text(md, encoding="utf-8")
    print(f"\n[完成] 结果已保存到 {out}")


if __name__ == "__main__":
    main()
