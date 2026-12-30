@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] 创建或复用 yolo-trainer 环境
call utils\conda_env.bat setup
if errorlevel 1 goto failed
echo [2/2] 安装基础依赖
"%YOLO_PREFIX%\python.exe" -m pip install -r requirements-base.txt
if errorlevel 1 goto failed
"%YOLO_PREFIX%\python.exe" -c "from PyQt6 import QtWidgets; import cv2, numpy, PIL, tqdm, mss"
if errorlevel 1 goto failed
echo 基础环境已就绪。请运行 02_安装推理环境.bat。
pause
exit /b 0
:failed
echo 基础环境安装失败，请查看上方错误。
pause
exit /b 1
