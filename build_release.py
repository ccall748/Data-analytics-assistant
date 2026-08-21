"""
打包脚本（方案 A）：生成干净的源码发布 zip。

用法：
    python build_release.py

输出：
    release/AI数据分析助手-v1.1.zip

包含：
    - 运行必需文件（app.py / config.py / modules / prompts / templates / start.bat）
    - 演示数据（test_sales.csv / test_orders.xlsx / test_products.xlsx）
    - 自动化测试套件（tests/ / benchmark.py / pytest.ini）

排除（默认白名单复制，天然不含敏感文件）：
    .env（API Key）、.venv、__pycache__、.git、outputs、截图、预览稿
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
VERSION = "v1.1"
RELEASE_DIR = ROOT / "release"
PACKAGE_NAME = "AI数据分析助手"
PACKAGE_DIR = RELEASE_DIR / PACKAGE_NAME

# 白名单：要复制的文件（相对项目根）
INCLUDE_FILES = [
    "app.py",
    "config.py",
    "requirements.txt",
    "start.bat",
    ".env.example",
    "pytest.ini",
    "benchmark.py",
    "README.md",
    "使用说明.txt",
    "test_sales.csv",
    "test_orders.xlsx",
    "test_products.xlsx",
]

# 白名单：要复制的目录
INCLUDE_DIRS = ["modules", "prompts", "templates", "tests"]


def main() -> None:
    # 清空旧构建
    if PACKAGE_DIR.exists():
        shutil.rmtree(PACKAGE_DIR)
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 复制文件
    for name in INCLUDE_FILES:
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, PACKAGE_DIR / name)
        else:
            print(f"[警告] 缺少文件：{name}")

    # 2. 复制目录（跳过 __pycache__）
    for name in INCLUDE_DIRS:
        src = ROOT / name
        if src.exists():
            shutil.copytree(
                src,
                PACKAGE_DIR / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        else:
            print(f"[警告] 缺少目录：{name}")

    # 3. 复制 Streamlit 配置（主题 + 上传大小限制）
    cfg = ROOT / ".streamlit" / "config.toml"
    if cfg.exists():
        dst = PACKAGE_DIR / ".streamlit"
        dst.mkdir(exist_ok=True)
        shutil.copy2(cfg, dst / "config.toml")

    # 4. 打包 zip
    zip_path = shutil.make_archive(
        str(RELEASE_DIR / f"{PACKAGE_NAME}-{VERSION}"),
        "zip",
        root_dir=RELEASE_DIR,
        base_dir=PACKAGE_NAME,
    )

    # 5. 统计
    n_files = sum(1 for p in PACKAGE_DIR.rglob("*") if p.is_file())
    print(f"[完成] 发布包已生成：{zip_path}")
    print(f"[内容] 共 {n_files} 个文件，位于 {PACKAGE_DIR}")


if __name__ == "__main__":
    main()
