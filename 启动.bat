@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================
echo   YOLO Trainer---jijifujiji_sys
echo ========================================
echo.

call utils\conda_env.bat
if errorlevel 1 goto failed
"%YOLO_PREFIX%\python.exe" main.py
if not errorlevel 1 exit /b 0
:failed
echo 启动失败。首次使用请依次运行 01 和 02 安装脚本。
pause
exit /b 1
