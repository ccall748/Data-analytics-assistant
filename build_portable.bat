@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo.
echo ╔══════════════════════════════════════════════════╗
echo ║     构建「便携版」— 接收者无需安装 Python         ║
echo ╚══════════════════════════════════════════════════╝
echo.
echo 本脚本会：复制项目文件 → 创建内置虚拟环境 → 安装依赖
echo 依赖约 500MB，耗时约 5~10 分钟，请耐心等待。
echo.

REM === 构建机需要 Python ===
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 构建机需要安装 Python 3.10+
    pause
    exit /b 1
)

set BUILD=release\AI数据分析助手-便携版

REM === 1. 清空旧构建 ===
if exist "%BUILD%" rmdir /s /q "%BUILD%"
mkdir "%BUILD%"

REM === 2. 复制项目文件 ===
echo [1/4] 复制项目文件...
copy app.py "%BUILD%\" >nul
copy config.py "%BUILD%\" >nul
copy requirements.txt "%BUILD%\" >nul
copy .env.example "%BUILD%\" >nul
copy README.md "%BUILD%\" >nul
copy 使用说明.txt "%BUILD%\" >nul 2>nul
copy test_sales.csv "%BUILD%\" >nul
copy test_orders.xlsx "%BUILD%\" >nul
copy test_products.xlsx "%BUILD%\" >nul
copy pytest.ini "%BUILD%\" >nul
copy benchmark.py "%BUILD%\" >nul
xcopy modules "%BUILD%\modules\" /E /I /Q >nul
xcopy prompts "%BUILD%\prompts\" /E /I /Q >nul
xcopy templates "%BUILD%\templates\" /E /I /Q >nul
xcopy tests "%BUILD%\tests\" /E /I /Q >nul
mkdir "%BUILD%\.streamlit" 2>nul
copy .streamlit\config.toml "%BUILD%\.streamlit\" >nul

REM === 3. 创建内置虚拟环境 ===
echo [2/4] 创建内置虚拟环境...
python -m venv "%BUILD%\.venv"
if %errorlevel% neq 0 (
    echo [错误] 虚拟环境创建失败
    pause
    exit /b 1
)

REM === 4. 安装依赖 ===
echo [3/4] 安装依赖（耗时较长，请耐心等待）...
call "%BUILD%\.venv\Scripts\activate.bat"
pip install -r requirements.txt -q -i https://pypi.tuna.tsinghua.edu.cn/simple 2>&1
if %errorlevel% neq 0 (
    echo [!] 清华镜像失败，尝试官方源...
    pip install -r requirements.txt -q 2>&1
)

REM === 5. 生成启动脚本（使用内置环境） ===
echo [4/4] 生成启动脚本...
copy "启动-便携版.bat" "%BUILD%\启动.bat" >nul

echo.
echo ╔══════════════════════════════════════════════════╗
echo ║                  构建完成！                      ║
echo ╚══════════════════════════════════════════════════╝
echo.
echo 便携版位于：%BUILD%
echo 将该文件夹整体压缩后发给对方；
echo 对方解压后双击「启动.bat」即可使用，无需安装 Python。
echo.
pause
