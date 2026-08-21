"""
安全代码执行沙箱 — 三层防护机制

这是整个系统最关键的安全模块。LLM 生成的代码在执行前会经过：
1. AST 静态分析 —— 拒绝危险导入和函数调用
2. 受限命名空间 —— 只暴露安全的内置函数和数据科学库
3. 线程超时中断 —— 防止死循环耗尽资源

同时负责捕获执行结果：print 输出、DataFrame、Plotly/Matplotlib 图表。
"""
import ast
import io
import sys
import threading
import traceback
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import numpy as np
import matplotlib
# 使用非交互式后端，避免弹出窗口
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from config import (
    CODE_TIMEOUT_SECONDS,
    MAX_OUTPUT_LENGTH,
    ALLOWED_IMPORTS,
    DANGEROUS_PATTERNS,
)


@dataclass
class ExecutionResult:
    """代码执行结果"""
    success: bool = True
    stdout: str = ""                 # print() 捕获的输出
    dataframes: list = field(default_factory=list)    # 生成的 DataFrame 列表
    plotly_figures: list = field(default_factory=list)  # Plotly 图表
    matplotlib_figures: list = field(default_factory=list)  # Matplotlib 图表
    error_message: str = ""          # 错误信息
    execution_time: float = 0.0      # 执行耗时（秒）
    code: str = ""                   # 执行的代码（用于展示）


class _CodeSafetyValidator(ast.NodeVisitor):
    """
    AST 遍历器，检查代码安全性。

    拒绝包含以下特征的代码：
    - 导入黑名单模块（os, subprocess, sys, shutil 等）
    - 调用危险函数（eval, exec, compile, __import__）
    - 文件操作（open 写模式）
    """

    def __init__(self):
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            if alias.name not in ALLOWED_IMPORTS:
                # 检查是否是允许模块的子模块
                allowed = False
                for allowed_mod in ALLOWED_IMPORTS:
                    if alias.name == allowed_mod or alias.name.startswith(allowed_mod + "."):
                        allowed = True
                        break
                if not allowed:
                    self.violations.append(f"禁止导入模块：{alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module:
            allowed = False
            for allowed_mod in ALLOWED_IMPORTS:
                if node.module == allowed_mod or node.module.startswith(allowed_mod + "."):
                    allowed = True
                    break
            if not allowed:
                self.violations.append(f"禁止导入模块：{node.module}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        # 检查 eval/exec/compile/__import__ 调用
        if isinstance(node.func, ast.Name):
            if node.func.id in ("eval", "exec", "compile", "__import__", "breakpoint"):
                self.violations.append(f"禁止调用函数：{node.func.id}()")
        # 检查 open() 调用
        if isinstance(node.func, ast.Name) and node.func.id == "open":
            self.violations.append("禁止调用 open() 函数")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        # 检查 os.system, subprocess.run 等链式调用
        full = self._get_attr_chain(node)
        for pattern in DANGEROUS_PATTERNS:
            if pattern in full or full.startswith(pattern.replace("(", "")):
                self.violations.append(f"禁止调用：{full}")
                break
        self.generic_visit(node)

    def _get_attr_chain(self, node: ast.Attribute) -> str:
        """获取属性链，如 os.system"""
        if isinstance(node.value, ast.Attribute):
            return self._get_attr_chain(node.value) + "." + node.attr
        elif isinstance(node.value, ast.Name):
            return node.value.id + "." + node.attr
        return node.attr


def validate_code_safety(code: str) -> tuple[bool, str]:
    """
    静态分析代码安全性。

    Args:
        code: 待执行的 Python 代码

    Returns:
        (是否安全, 违规描述)
    """
    # 第一层：字符串关键字检查（快速扫描）
    code_lower = code.lower()
    for pattern in DANGEROUS_PATTERNS:
        if pattern in code_lower:
            return False, f"代码包含危险模式：{pattern}"

    # 第二层：AST 语法树检查（精确分析）
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"代码语法错误：{e}"

    validator = _CodeSafetyValidator()
    validator.visit(tree)

    if validator.violations:
        return False, "；".join(validator.violations)

    return True, ""


def build_safe_namespace(
    dfs: dict[str, pd.DataFrame] | pd.DataFrame,
) -> dict[str, Any]:
    """
    构建安全的执行命名空间。

    支持单表和多表模式：
    - 单表：注入 `df` 变量（向后兼容）
    - 多表：注入 `dfs` 字典 + 独立 `df_表名` 变量

    只包含：
    - 安全的 Python 内置函数
    - 数据科学常用库
    - 用户的 DataFrame 数据
    - 图表字体辅助函数
    """
    # ── 归一到 dict 格式 ──
    if isinstance(dfs, pd.DataFrame):
        dfs_dict = {"数据": dfs}
        single_mode = True
    else:
        dfs_dict = dfs
        single_mode = False

    # 安全的内置函数白名单
    safe_builtins = {
        "print": print,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "sorted": sorted,
        "reversed": reversed,
        "min": min,
        "max": max,
        "sum": sum,
        "abs": abs,
        "round": round,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "type": type,
        "isinstance": isinstance,
        "hasattr": hasattr,
        "getattr": getattr,
        "setattr": setattr,
        "len": len,
        "map": map,
        "filter": filter,
        "any": any,
        "all": all,
        "format": format,
        "divmod": divmod,
        "pow": pow,
        "slice": slice,
        "super": super,
        "object": object,
        "staticmethod": staticmethod,
        "classmethod": classmethod,
        "property": property,
        "True": True,
        "False": False,
        "None": None,
        "__import__": __import__,  # Python import 语句的底层实现（必须包含）
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "AttributeError": AttributeError,
        "ZeroDivisionError": ZeroDivisionError,
        "StopIteration": StopIteration,
        "RuntimeError": RuntimeError,
    }

    # 确保中文字体在每次执行前都已配置（防止图表中文乱码）
    from modules.visualization import setup_chinese_font
    setup_chinese_font()

    # 预导入的数据科学库
    import scipy.stats as scipy_stats
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    namespace = {
        "__builtins__": safe_builtins,
        # 数据处理
        "pd": pd,
        "np": np,
        # 可视化
        "px": px,
        "go": go,
        "plt": plt,
        "sns": sns,
        # 统计与机器学习
        "scipy_stats": scipy_stats,
        "StandardScaler": StandardScaler,
        "MinMaxScaler": MinMaxScaler,
        "LabelEncoder": LabelEncoder,
        "KMeans": KMeans,
        "PCA": PCA,
        # 其他
        "warnings": warnings,
    }

    # ── 注入数据变量 ──
    # 始终提供 dfs 字典
    namespace["dfs"] = {name: df.copy() for name, df in dfs_dict.items()}

    # 为每张表创建独立变量 df_表名
    for name, df in dfs_dict.items():
        namespace[f"df_{name}"] = df.copy()

    # 向后兼容：单表时也提供 df 变量
    if single_mode:
        first_name = list(dfs_dict.keys())[0]
        namespace["df"] = df.copy()

    return namespace


def _run_code_in_thread(
    code: str,
    namespace: dict,
    result_holder: dict,
) -> None:
    """
    在独立线程中执行代码，结果存入 result_holder。
    """
    try:
        exec(code, namespace)
        result_holder["success"] = True
    except Exception as e:
        result_holder["success"] = False
        result_holder["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    finally:
        result_holder["done"] = True


def execute_code(
    code: str,
    dfs: dict[str, pd.DataFrame] | pd.DataFrame,
) -> ExecutionResult:
    """
    安全执行 LLM 生成的 Python 代码。

    流程：
    1. AST 安全检查
    2. 构建受限命名空间
    3. 在独立线程中执行（带超时）
    4. 捕获 stdout、图表、DataFrame

    Args:
        code: 待执行的 Python 代码
        dfs: 用户的数据表，可以是单个 DataFrame 或 {表名: DataFrame} 字典

    Returns:
        ExecutionResult 包含所有输出
    """
    # 第一步：安全检查
    is_safe, violation_msg = validate_code_safety(code)
    if not is_safe:
        return ExecutionResult(
            success=False,
            error_message=f"安全检查未通过：{violation_msg}",
            code=code,
        )

    # 第二步：记录执行前的图表状态（用于增量捕获）
    pre_plotly_ids = set(id(f) for f in plt.get_fignums() if plt.figure(f).axes)
    pre_mpl_nums = set(plt.get_fignums())

    # 第三步：构建安全命名空间
    namespace = build_safe_namespace(dfs)

    # 第四步：重定向 stdout
    stdout_buffer = io.StringIO()
    original_stdout = sys.stdout

    # 第五步：在线程中执行（带超时）
    result_holder = {"done": False, "success": False, "error": ""}

    start_time = time.time()

    try:
        sys.stdout = stdout_buffer

        thread = threading.Thread(
            target=_run_code_in_thread,
            args=(code, namespace, result_holder),
            daemon=True,
        )
        thread.start()
        thread.join(timeout=CODE_TIMEOUT_SECONDS)

        if thread.is_alive():
            # 超时 —— 线程无法强制杀死，但标记为失败
            return ExecutionResult(
                success=False,
                stdout=stdout_buffer.getvalue()[:MAX_OUTPUT_LENGTH],
                error_message=f"代码执行超时（>{CODE_TIMEOUT_SECONDS}秒），可能存在死循环。请简化分析问题或调整超时时间。",
                execution_time=CODE_TIMEOUT_SECONDS,
                code=code,
            )

        # 等待线程确认完成
        thread.join(timeout=1)

    finally:
        sys.stdout = original_stdout

    execution_time = time.time() - start_time

    # 第六步：收集执行结果
    stdout_text = stdout_buffer.getvalue()
    if len(stdout_text) > MAX_OUTPUT_LENGTH:
        stdout_text = stdout_text[:MAX_OUTPUT_LENGTH] + "\n\n... (输出已截断)"

    # 收集新的 matplotlib 图表
    mpl_figures = []
    current_mpl_nums = set(plt.get_fignums())
    new_mpl_nums = current_mpl_nums - pre_mpl_nums
    for num in sorted(new_mpl_nums):
        fig = plt.figure(num)
        if fig.axes:
            mpl_figures.append(fig)

    # 收集 plotly 图表（从命名空间中按类型查找）
    plotly_figures = []
    for key, value in namespace.items():
        if key.startswith("_"):
            continue
        if isinstance(value, go.Figure):
            plotly_figures.append(value)

    # 收集 DataFrame（用户在代码中创建的新 DataFrame）
    dataframes = []
    for key, value in namespace.items():
        if key.startswith("_") or key == "df" or key == "dfs" or key.startswith("df_"):
            continue
        if isinstance(value, pd.DataFrame) and not value.empty:
            # 添加名称标记
            value.attrs["name"] = key
            dataframes.append(value)

    # 如果执行有错误
    error_msg = ""
    if not result_holder.get("success", True):
        error_msg = result_holder.get("error", "未知执行错误")
        # 截断过长错误
        if len(error_msg) > MAX_OUTPUT_LENGTH:
            error_msg = error_msg[:MAX_OUTPUT_LENGTH] + "\n... (错误信息已截断)"

    return ExecutionResult(
        success=result_holder.get("success", False) or not error_msg,
        stdout=stdout_text,
        dataframes=dataframes,
        plotly_figures=plotly_figures,
        matplotlib_figures=mpl_figures,
        error_message=error_msg,
        execution_time=round(execution_time, 3),
        code=code,
    )
