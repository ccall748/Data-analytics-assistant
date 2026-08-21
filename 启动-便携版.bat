@echo off
chcp 65001 >nul
title AI 数据分析助手
cd /d "%~dp0"

REM === 首次运行：配置 API Key ===
if not exist .env (
    copy .env.example .env >nul
    echo.
    echo 请在弹出的窗口中填入你的 API Key（DeepSeek / Anthropic / OpenAI 三选一）
    echo 保存（Ctrl+S）后关闭窗口，回到本窗口按任意键继续...
    echo.
    start notepad .env
    pause >nul
)

REM === 使用内置虚拟环境启动（无需自行安装 Python） ===
if not exist .venv\Scripts\python.exe (
    echo [错误] 未找到内置运行环境，请确认 .venv 文件夹完整。
    pause
    exit /b 1
)

echo 正在启动 AI 数据分析助手...
echo 服务器就绪后浏览器将自动打开 http://localhost:8501
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.headless false
pause
