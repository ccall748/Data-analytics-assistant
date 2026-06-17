@echo off
chcp 65001 >nul
title AI 数据分析助手

cd /d "%~dp0"

echo.
echo ╔══════════════════════════════════════════════╗
echo ║       🧠 AI 数据分析助手 - 启动中...        ║
echo ╚══════════════════════════════════════════════╝
echo.

REM === 检查 Python ===
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未找到 Python，请先安装 Anaconda 或 Python 3.10+
    echo 下载地址：https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [√] Python 已就绪

REM === 检查 .env 文件 ===
if not exist .env (
    echo.
    echo ╔══════════════════════════════════════════════╗
    echo ║  首次运行：需要配置 API Key                  ║
    echo ╚══════════════════════════════════════════════╝
    echo.
    echo 即将打开配置向导...
    echo.

    REM 从模板创建 .env
    copy .env.example .env >nul

    echo 请在弹出的窗口中填入你的 API Key（二选一）：
    echo.
    echo   • Anthropic API Key（推荐）
    echo     获取地址：https://console.anthropic.com/settings/keys
    echo   • OpenAI API Key
    echo     获取地址：https://platform.openai.com/api-keys
    echo.
    echo 填入后保存文件（Ctrl+S），关闭窗口，然后按任意键继续...

    start notepad .env
    pause >nul

    echo.
)

REM === 检查/创建虚拟环境 ===
if not exist .venv (
    echo [*] 正在创建虚拟环境（首次运行需要等待片刻）...
    python -m venv .venv
    echo [√] 虚拟环境已创建
)

REM === 激活虚拟环境 ===
call .venv\Scripts\activate.bat

REM === 安装依赖 ===
echo [*] 正在检查依赖...
pip install -r requirements.txt -q 2>&1
if %errorlevel% neq 0 (
    echo [!] 部分依赖安装失败，尝试继续...
)
echo [√] 依赖已就绪

REM === 启动应用 ===
echo.
echo ╔══════════════════════════════════════════════╗
echo ║  正在启动 AI 数据分析助手...                 ║
echo ║  浏览器将自动打开 http://localhost:8501      ║
echo ║  按 Ctrl+C 可停止应用                        ║
echo ╚══════════════════════════════════════════════╝
echo.

start http://localhost:8501

streamlit run app.py --server.port 8501 --server.headless true

pause
