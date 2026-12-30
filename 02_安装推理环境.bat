@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
call utils\conda_env.bat
if errorlevel 1 goto failed
echo YOLO Trainer - PyTorch + ONNX Runtime
"%YOLO_PREFIX%\python.exe" utils\install_inference.py %*
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo 推理环境尚未就绪，请查看上方错误。
pause
exit /b 1
