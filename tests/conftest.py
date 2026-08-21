"""
pytest 全局配置。

- 将项目根目录加入 sys.path，保证 `from modules.xxx import ...` 和 `from config import ...` 可用
- 提供共享测试夹具
"""
import sys
from pathlib import Path

import pytest
import numpy as np
import pandas as pd

# ── 项目根目录加入 sys.path ─────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_sales_df() -> pd.DataFrame:
    """构造确定性的销售样例 DataFrame：含日期 / 分类 / 数值列，供多模块复用。"""
    rng = np.random.RandomState(42)
    n = 200
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    return pd.DataFrame({
        "日期": rng.choice(dates, n),
        "产品": rng.choice(["笔记本", "手机", "耳机", "显示器", "键盘"], n),
        "地区": rng.choice(["北京", "上海", "广州", "深圳"], n),
        "销售额": np.round(rng.uniform(100, 5000, n), 2),
        "数量": rng.randint(1, 50, n),
        "单价": np.round(rng.uniform(10, 500, n), 2),
    })
