@echo off
chcp 65001 >nul
rem 双击启动 Research Loop。第一次会准备运行环境，之后直接打开网页。
cd /d "%~dp0.."
set PYTHONDONTWRITEBYTECODE=1
set "HOME_DIR=%USERPROFILE%\ResearchLoop"
set "OWN=%HOME_DIR%\.venv\Scripts\python.exe"
if exist "%OWN%" (
  "%OWN%" -c "import numpy, pandas, sklearn" >nul 2>&1 && goto run
)
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 (
  echo 这台电脑还没有 Python 3.10 或更新的版本。
  echo 请先到 https://www.python.org/downloads/ 下载安装，再双击一次。
  pause
  exit /b 1
)
echo 第一次使用，需要从网上下载计算组件（约 100 MB），放在 %HOME_DIR%。
set /p ok=现在下载吗？输入 y 回车继续：
if /i not "%ok%"=="y" exit /b 0
if not exist "%HOME_DIR%" mkdir "%HOME_DIR%"
py -3 -m venv "%HOME_DIR%\.venv" && "%OWN%" -m pip install --quiet --disable-pip-version-check numpy pandas scikit-learn
if errorlevel 1 (
  echo 没有装好。请检查网络后再双击一次。
  pause
  exit /b 1
)
:run
"%OWN%" -m lib.graph_loop --home "%HOME_DIR%"
pause
