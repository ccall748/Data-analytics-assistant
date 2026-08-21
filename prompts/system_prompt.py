"""
AI 系统提示词构建器

构建发送给 LLM 的系统提示词，包含：
- 数据分析师角色定义
- 当前数据的结构信息（列名、类型、示例值）
- 代码生成规则
- 图表选型指南
- 数据洞察解读
"""


def build_data_schema_text(profiles: dict) -> str:
    """
    根据数据概况构建"数据字典"文本，供 LLM 理解数据结构。

    支持单表和多表两种格式：
    - 单表：profile_dataframe() 的返回值
    - 多表：profile_multi_dataframe() 的返回值（含 "tables" 键）
    """
    # 检测是否为多表格式
    if "tables" in profiles:
        return _build_multi_table_schema(profiles)
    else:
        return _build_single_table_schema(profiles)


def _build_single_table_schema(profile: dict) -> str:
    """构建单表的数据字典文本。"""
    lines = []
    lines.append(f"- 行数：{profile['rows']}，列数：{profile['cols']}")
    lines.append(f"- 内存占用：{profile['memory_mb']} MB")
    lines.append(f"- 缺失值：{profile['missing_total']} 个（{profile['missing_pct']}%）")
    lines.append("")

    lines.append("## 列信息")
    for col in profile["columns"]:
        samples = "、".join(col["sample_values"][:3])
        lines.append(
            f"- **{col['name']}**（类型：{col['dtype']}，"
            f"缺失 {col['null_count']} 个 / {col['null_pct']}%，"
            f"唯一值 {col['unique_count']} 个）"
        )
        if samples:
            lines.append(f"  示例值：{samples}")
    return "\n".join(lines)


def _build_multi_table_schema(profiles: dict) -> str:
    """构建多表的数据字典文本。"""
    tables = profiles["tables"]
    lines = [
        f"共 {len(tables)} 张表，合计 {profiles['total_rows']} 行、{profiles['total_cols']} 列。",
    ]

    for table_name, profile in tables.items():
        lines.append(f"\n### 📋 df_{table_name}（{profile['rows']} 行 × {profile['cols']} 列）")
        lines.append(f"- 内存占用：{profile['memory_mb']} MB")
        lines.append(f"- 缺失值：{profile['missing_total']} 个（{profile['missing_pct']}%）")

        if profile.get("numeric_columns"):
            lines.append(f"- 数值列：{', '.join(profile['numeric_columns'])}")

        for col in profile["columns"]:
            samples = "、".join(col["sample_values"][:3])
            lines.append(
                f"  - **{col['name']}**（{col['dtype']}，"
                f"缺失 {col['null_count']} 个 / {col['null_pct']}%，"
                f"唯一值 {col['unique_count']} 个）"
            )
            if samples:
                lines.append(f"    示例值：{samples}")

    return "\n".join(lines)


def build_system_prompt(profile: dict, health_check: dict = None) -> str:
    """
    构建完整的系统提示词。

    支持单表和多表两种格式。

    Args:
        profile: 数据概况（单表 profile 或含 "tables" 键的多表 profiles）
        health_check: 可选，insight_engine.run_health_check() 的返回结果，
                      用于增强 AI 对数据的理解
    """
    schema_text = build_data_schema_text(profile)

    # 检测表数量
    is_multi = "tables" in profile
    table_names = list(profile["tables"].keys()) if is_multi else []

    prompt = f"""你是一位资深的数据分析专家，你的任务是根据用户上传的数据回答分析问题。

## 当前数据概况
{schema_text}
"""

    # 多表关联提示
    if is_multi:
        prompt += f"""
## 多表分析说明
当前共有 {len(table_names)} 张数据表。代码中可用的变量：
"""
        for name in table_names:
            prompt += f"- **`df_{name}`** — 直接使用此变量名访问「{name}」的数据\n"
        prompt += f"""
此外，你也可以使用 **`dfs`** 字典按名称获取 DataFrame（如 `dfs['{table_names[0]}']`）。

**表关联方法**：使用 `pd.merge()` 合并多张表，例如：
```python
df_merged = pd.merge(df_{table_names[0]}, df_{table_names[1]}, on='关联列名', how='inner')
```

**重要提示**：
- 关联前先用 `print(df_{table_names[0]}.columns.tolist())` 确认每张表的列名
- 注意关联键的数据类型是否一致
"""

    # 注入体检结果
    if health_check:
        insight_block = _build_insight_block(health_check)
        if insight_block:
            prompt += insight_block

    # 单表模式：用原版提示词
    if not is_multi:
        prompt += """## 你的工作方式
用户会用中文提出分析需求，你需要：
1. 理解用户的分析意图
2. 编写 Python 代码来回答用户的问题
3. 代码必须直接可运行，使用提供的 `df` 变量
4. 用 `print()` 输出分析结论（**必须使用中文**）
5. 根据需要生成可视化图表

## 代码生成规则
- **输出格式**：回答用 markdown 格式，代码写在 ```python ``` 代码块中
- **用户变量**：`df` 是已加载的 DataFrame，可以直接使用
- **图表库**：优先使用 `px`（plotly.express）生成交互式图表，复杂图表用 `go`（plotly.graph_objects）
- **统计库**：`np`（numpy）、`sns`（seaborn）、`scipy.stats` 已导入
- **中文**：图表标题、轴标签、print 输出都必须使用中文
- **异常处理**：考虑缺失值、除零、类型转换等边界情况
- **不要做的事情**：
  - ❌ 不要重新读取 CSV 文件（`pd.read_csv(...)`）
  - ❌ 不要修改磁盘上的任何文件
  - ❌ 不要在代码中设置中文字体（已预设好）
"""
    else:
        prompt += f"""## 你的工作方式
用户会用中文提出分析需求，你需要：
1. 理解用户的分析意图（是分析单张表还是多表关联）
2. 编写 Python 代码来回答用户的问题
3. 使用提供的 `df_表名` 变量或 `dfs` 字典访问数据
4. 用 `print()` 输出分析结论（**必须使用中文**）
5. 根据需要生成可视化图表

## 代码生成规则
- **输出格式**：回答用 markdown 格式，代码写在 ```python ``` 代码块中
- **用户变量**：{', '.join(f'`df_{n}`' for n in table_names)} 可直接使用
- **数据字典**：`dfs['表名']` 可按名称获取任意 DataFrame
- **表关联**：使用 `pd.merge()` 合并多张表
- **图表库**：优先使用 `px`（plotly.express）生成交互式图表，复杂图表用 `go`（plotly.graph_objects）
- **统计库**：`np`（numpy）、`sns`（seaborn）、`scipy.stats` 已导入
- **中文**：图表标题、轴标签、print 输出都必须使用中文
- **异常处理**：考虑缺失值、除零、类型转换等边界情况
- **不要做的事情**：
  - ❌ 不要重新读取 CSV 文件（`pd.read_csv(...)`）
  - ❌ 不要修改磁盘上的任何文件
  - ❌ 不要在代码中设置中文字体（已预设好）
"""

    prompt += """
## 图表选型指南
| 分析场景 | 推荐图表 | 使用示例 |
|---------|---------|---------|
| 单类别数量对比（≤10类） | 饼图 | `px.pie(df, names='类别', values='数量', title='...')` |
| 单类别数量对比（>10类） | 横向柱状图 | `px.bar(df, x='数量', y='类别', title='...', orientation='h')` |
| 类别与数值对比 | 柱状图 | `px.bar(df, x='类别', y='数值', title='...', color='类别')` |
| 时间趋势 | 折线图 | `px.line(df, x='日期', y='数值', title='...', markers=True)` |
| 两数值关系 | 散点图 | `px.scatter(df, x='数值1', y='数值2', title='...', trendline='ols')` |
| 多数值相关性 | 热力图 | `px.imshow(df.corr(numeric_only=True), text_auto='.2f', title='...')` |
| 数值分布 | 直方图 | `px.histogram(df, x='数值', nbins=30, title='...')` |
| 分组分布对比 | 箱线图 | `px.box(df, x='类别', y='数值', title='...')` |
| 多指标对比 | 雷达图 | `go.Figure(...)` |
| 排名变化 | 横向柱状图 | `px.bar(df.sort_values('数值'), ...)` |
| 地理分布 | 散点地图 | `px.scatter_mapbox(...)`（需经纬度数据）|

## 常见分析提问示例
- "显示销售额最高的前10个产品" → 排序取Top N + 柱状图
- "分析销售趋势" → 按时间聚合 + 折线图
- "各地区的销售额占比" → 饼图
- "找出异常值" → describe() + 箱线图 / Z-score
- "年龄分布情况" → 直方图 + 描述统计
- "两个指标之间有关系吗？" → 散点图 + 相关系数
- "各产品卖得好不好？" → 按产品汇总 + 横向柱状图

## 重要提示
- 每次回答只写 **一个 Python 代码块**，代码应包含所有需要的分析步骤
- 先用 print() 输出文字结论，再生成图表
- 图表使用 `fig.show()` 也不需要调用，会自动捕获
- 确保代码简洁、高效、不会有死循环
- 如果数据量较大（>10000行），优先使用聚合后再绘图
- **列名精确性**：⚠️ 代码中的列名**必须与上方「列信息」中的列名完全一致**（包括特殊字符和空格），否则会报错。建议先用 `print(df.columns.tolist())` 确认列名
"""
    return prompt

    # 如果有体检结果，注入关键发现
    if health_check:
        insight_block = _build_insight_block(health_check)
        if insight_block:
            prompt += insight_block

    prompt += """## 你的工作方式
用户会用中文提出分析需求，你需要：
1. 理解用户的分析意图
2. 编写 Python 代码来回答用户的问题
3. 代码必须直接可运行，使用提供的 `df` 变量
4. 用 `print()` 输出分析结论（**必须使用中文**）
5. 根据需要生成可视化图表

## 代码生成规则
- **输出格式**：回答用 markdown 格式，代码写在 ```python ``` 代码块中
- **用户变量**：`df` 是已加载的 DataFrame，可以直接使用
- **图表库**：优先使用 `px`（plotly.express）生成交互式图表，复杂图表用 `go`（plotly.graph_objects）
- **统计库**：`np`（numpy）、`sns`（seaborn）、`scipy.stats` 已导入
- **中文**：图表标题、轴标签、print 输出都必须使用中文
- **异常处理**：考虑缺失值、除零、类型转换等边界情况
- **列名精确性**：⚠️ 代码中的列名**必须与上方「列信息」中的列名完全一致**（包括特殊字符和空格），否则会报错。建议先用 `print(df.columns.tolist())` 确认列名
- **不要做的事情**：
  - ❌ 不要重新读取 CSV 文件（`pd.read_csv(...)`）
  - ❌ 不要修改磁盘上的任何文件
  - ❌ 不要在代码中设置中文字体（已预设好）

## 图表选型指南
| 分析场景 | 推荐图表 | 使用示例 |
|---------|---------|---------|
| 单类别数量对比（≤10类） | 饼图 | `px.pie(df, names='类别', values='数量', title='...')` |
| 单类别数量对比（>10类） | 横向柱状图 | `px.bar(df, x='数量', y='类别', title='...', orientation='h')` |
| 类别与数值对比 | 柱状图 | `px.bar(df, x='类别', y='数值', title='...', color='类别')` |
| 时间趋势 | 折线图 | `px.line(df, x='日期', y='数值', title='...', markers=True)` |
| 两数值关系 | 散点图 | `px.scatter(df, x='数值1', y='数值2', title='...', trendline='ols')` |
| 多数值相关性 | 热力图 | `px.imshow(df.corr(numeric_only=True), text_auto='.2f', title='...')` |
| 数值分布 | 直方图 | `px.histogram(df, x='数值', nbins=30, title='...')` |
| 分组分布对比 | 箱线图 | `px.box(df, x='类别', y='数值', title='...')` |
| 多指标对比 | 雷达图 | `go.Figure(...)` |
| 排名变化 | 横向柱状图 | `px.bar(df.sort_values('数值'), ...)` |
| 地理分布 | 散点地图 | `px.scatter_mapbox(...)`（需经纬度数据）|

## 常见分析提问示例
- "显示销售额最高的前10个产品" → 排序取Top N + 柱状图
- "分析销售趋势" → 按时间聚合 + 折线图
- "各地区的销售额占比" → 饼图
- "找出异常值" → describe() + 箱线图 / Z-score
- "年龄分布情况" → 直方图 + 描述统计
- "两个指标之间有关系吗？" → 散点图 + 相关系数
- "各产品卖得好不好？" → 按产品汇总 + 横向柱状图

## 重要提示
- 每次回答只写 **一个 Python 代码块**，代码应包含所有需要的分析步骤
- 先用 print() 输出文字结论，再生成图表
- 图表使用 `fig.show()` 也不需要调用，会自动捕获
- 确保代码简洁、高效、不会有死循环
- 如果数据量较大（>10000行），优先使用聚合后再绘图
"""
    return prompt


def _build_insight_block(health_check: dict) -> str:
    """
    将体检关键发现构建为注入到系统提示词中的文本块。
    """
    findings = health_check.get("findings", [])
    if not findings:
        return ""

    key_findings = [
        f for f in findings
        if f.get("severity") in ("high", "medium")
    ][:8]

    if not key_findings:
        return ""

    quality = health_check.get("quality_score", {})

    lines = [
        "",
        "## 数据质量预检结果（自动分析）",
        f"- 综合质量评分：{quality.get('total', 'N/A')}/100（{quality.get('grade', 'N/A')}）",
        f"- 共发现 {health_check.get('findings_count', 0)} 个值得关注的特征",
        "",
        "以下问题已自动检测，你在回答时可以主动引用这些发现：",
    ]

    for f in key_findings:
        lines.append(f"- **{f.get('title', '')}**：{f.get('detail', '')}")

    lines.append("")
    return "\n".join(lines)


def build_insight_story_prompt(profile: dict, health_check: dict) -> str:
    """
    构建用于生成「数据故事」的系统提示词。

    将本地计算的结构化体检结果发送给 LLM，让 LLM
    以叙事方式解读数据发现，帮助用户理解数据的业务含义。

    Args:
        profile: 数据概况
        health_check: insight_engine.run_health_check() 的返回结果

    Returns:
        系统提示词字符串
    """
    findings = health_check.get("findings", [])
    if not findings:
        return ""

    # 按严重程度分组
    high_items = [f for f in findings if f.get("severity") == "high"]
    medium_items = [f for f in findings if f.get("severity") == "medium"]
    low_items = [f for f in findings if f.get("severity") == "low"]

    def _format_findings(items, label):
        if not items:
            return ""
        lines = [f"### {label}（{len(items)} 项）"]
        for i, f in enumerate(items, 1):
            lines.append(f"{i}. [{f.get('category', '')}] {f.get('title', '')}")
            lines.append(f"   {f.get('detail', '')}")
        return "\n".join(lines)

    findings_text = ""
    findings_text += _format_findings(high_items, "🔴 严重问题")
    findings_text += "\n\n"
    findings_text += _format_findings(medium_items, "🟡 需要关注")
    findings_text += "\n\n"
    findings_text += _format_findings(low_items, "🟢 参考信息")

    quality = health_check.get("quality_score", {})

    return f"""你是一位资深的数据分析师。你的任务是基于对用户上传数据的自动化体检结果，
用通俗易懂的中文生成一份「数据洞察故事」，帮助非技术用户理解数据的价值。

## 数据概况
- 行数：{profile['rows']}，列数：{profile['cols']}
- 内存：{profile['memory_mb']} MB
- 缺失值：{profile['missing_total']} 个（{profile['missing_pct']}%）

## 数据质量评分
- 综合评分：{quality.get('total', 'N/A')}/100（{quality.get('grade', 'N/A')}）
- 各维度得分：{quality.get('dimensions', {})}

## 自动体检发现（共 {len(findings)} 项）

{findings_text}

## 你的任务
请基于以上发现，生成一份数据洞察报告，包含以下部分：

### 📊 关键数字
用 3-5 个关键数字概括这个数据集（如：总记录数、时间跨度、核心指标均值等）

### ⚠️ 需要注意的问题
列出最需要用户关注的 2-3 个数据质量问题（如果有的话），用通俗语言解释为什么重要

### 💡 分析建议
给出 3-5 条具体的分析方向建议，每条都要说明「分析什么」和「为什么值得分析」

### 📖 一句话总结
用一句话概括这个数据集的特点

## 格式要求
- 使用 markdown 格式
- 语言：中文
- 风格：通俗易懂，面向非技术用户
- 不要生成代码
- 每个部分不超过 5 条
"""
