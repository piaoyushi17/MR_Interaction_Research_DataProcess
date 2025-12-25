@echo off
chcp 65001 >nul
echo ====================================
echo   PanelDuration数据分析工具
echo ====================================
echo.

REM 检查Python是否安装
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误: 未检测到Python，请先安装Python
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo 检查Python依赖包...
echo.

REM 安装pandas（如果没有安装）
python -c "import pandas" >nul 2>&1
if %errorlevel% neq 0 (
    echo 正在安装pandas...
    pip install pandas
    echo.
)

echo 开始运行分析脚本...
echo.
python analyze_panel_duration.py

pause
