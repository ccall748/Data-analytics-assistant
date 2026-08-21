@echo off
chcp 65001 >nul
title AI 数据分析助手

cd /d "%~dp0"

echo.
echo ╔══════════════════════════════════════════════════╗
echo ║         🧠 AI 数据分析助手 - 启动中...          ║
echo ╚══════════════════════════════════════════════════╝
echo.

REM === 检查 Python ===
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未找到 Python，请先安装 Python 3.10+
    echo 下载地址：https://www.python.org/downloads/
    echo 安装时请务必勾选 "Add python.exe to PATH"
    pause
    exit /b 1
)

echo [√] Python 已就绪

REM === 检查 .env 文件 ===
if not exist .env (
    echo.
    echo ╔══════════════════════════════════════════════════╗
    echo ║        首次运行：需要配置 API Key                ║
    echo ╚══════════════════════════════════════════════════╝
    echo.
    echo 即将打开配置向导...
    echo.

    REM 从模板创建 .env
    copy .env.example .env >nul

    echo 请在弹出的窗口中填入你的 API Key（三选一）：
    echo.
    echo   • DeepSeek（国内推荐，性价比高）
    echo     获取地址：https://platform.deepseek.com
    echo   • Anthropic Claude
    echo     获取地址：https://console.anthropic.com/settings/keys
    echo   • OpenAI
    echo     获取地址：https://platform.openai.com/api-keys
    echo.
    echo 填入后保存文件（Ctrl+S），关闭窗口，然后按任意键继续...

    start notepad .env
    pause >nul

    echo.
)

REM === 检查/创建虚拟环境 ===
if not exist .venv\Scripts\python.exe (
    echo [*] 正在创建虚拟环境（首次运行需要等待片刻）...
    python -m venv .venv
)
if not exist .venv\Scripts\python.exe (
    echo [错误] 虚拟环境创建失败，请确认已正确安装 Python 3.10+
    pause
    exit /b 1
)
echo [√] 虚拟环境已就绪

REM === 安装依赖 ===
echo [*] 正在安装依赖（首次运行约 2-10 分钟，请耐心等待）...
.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple 2>&1
if %errorlevel% neq 0 (
    echo [!] 清华镜像安装失败，尝试官方源...
    .venv\Scripts\python.exe -m pip install -r requirements.txt 2>&1
)

REM === 校验依赖是否安装成功 ===
.venv\Scripts\python.exe -c "import streamlit" >nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo ╔══════════════════════════════════════════════════╗
    echo ║       [错误] 依赖安装失败，无法启动应用          ║
    echo ╚══════════════════════════════════════════════════╝
    echo.
    echo 可能原因：未联网、防火墙拦截、或网络代理设置问题。
    echo 解决办法：
    echo   1. 确认能正常上网，然后重新双击 start.bat
    echo   2. 若反复失败，可手动执行：
    echo      .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)
echo [√] 依赖已就绪

REM === 启动应用 ===
echo.
echo ╔══════════════════════════════════════════════════╗
echo ║        正在启动 AI 数据分析助手...               ║
echo ║        服务器就绪后浏览器将自动打开               ║
echo ║        地址：http://localhost:8501                ║
echo ║        按 Ctrl+C 可停止应用                       ║
echo ╚══════════════════════════════════════════════════╝
echo.

.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.headless false

pause
