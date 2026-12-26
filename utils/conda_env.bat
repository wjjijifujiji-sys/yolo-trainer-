@echo off
rem Called from the project root. Keep environment changes in the caller's setlocal.
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
call :find_env
if defined YOLO_PREFIX goto ready
if /i not "%~1"=="setup" goto missing

rem Use base Python directly, including when the conda.exe launcher is broken.
set "CONDA_BASE="
if defined CONDA_EXE for %%F in ("%CONDA_EXE%") do set "CONDA_BASE=%%~dpF.."
for /f "delims=" %%F in ('where conda.bat 2^>nul') do if not defined CONDA_BASE set "CONDA_BASE=%%~dpF.."
for %%F in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3") do (
    if not defined CONDA_BASE if exist "%%~F\condabin\conda.bat" set "CONDA_BASE=%%~F"
)
if not defined CONDA_BASE goto no_conda
if not exist "%CONDA_BASE%\python.exe" goto no_conda
rem Only create at a known, unused path. "conda create -y -n" can remove
rem existing environments when the user's environments.txt is incomplete.
if not defined USERPROFILE goto missing
set "YOLO_PREFIX=%USERPROFILE%\.conda\envs\yolo-trainer"
if exist "%YOLO_PREFIX%" (
    echo 目标目录已存在，请检查该目录，脚本不会覆盖它。
    exit /b 1
)
"%CONDA_BASE%\python.exe" -m conda create --prefix "%YOLO_PREFIX%" python=3.11 pip -y
if errorlevel 1 exit /b 1
goto ready

:no_conda
    echo 未找到 Conda。请先安装 Miniconda，或在 Anaconda Prompt 里运行脚本。
    exit /b 1

:ready
if not exist "%YOLO_PREFIX%\python.exe" goto missing
set "CONDA_PREFIX=%YOLO_PREFIX%"
set "CONDA_DEFAULT_ENV=yolo-trainer"
set "PATH=%YOLO_PREFIX%;%YOLO_PREFIX%\Library\bin;%YOLO_PREFIX%\Scripts;%PATH%"
echo Python: %YOLO_PREFIX%\python.exe
"%YOLO_PREFIX%\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32 else 'Expected 64-bit Python 3.11 in yolo-trainer')"
exit /b %errorlevel%

:find_env
set "YOLO_PREFIX="
if /i "%CONDA_DEFAULT_ENV%"=="yolo-trainer" if exist "%CONDA_PREFIX%\conda-meta\history" set "YOLO_PREFIX=%CONDA_PREFIX%"
if not defined YOLO_PREFIX if exist "%USERPROFILE%\.conda\envs\yolo-trainer\conda-meta\history" set "YOLO_PREFIX=%USERPROFILE%\.conda\envs\yolo-trainer"
if not defined YOLO_PREFIX if exist "%USERPROFILE%\.conda\environments.txt" (
    for /f "usebackq delims=" %%D in ("%USERPROFILE%\.conda\environments.txt") do (
        if /i "%%~nxD"=="yolo-trainer" if exist "%%D\conda-meta\history" set "YOLO_PREFIX=%%D"
    )
)
exit /b 0
:missing
echo 未找到 yolo-trainer 环境，请先运行 01_一键安装Conda环境.bat。
exit /b 1
