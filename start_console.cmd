@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONPATH=src;robot"
set "CONSOLE_PYTHON=%USERPROFILE%\anaconda3\envs\uav_agent\python.exe"
if not exist "%CONSOLE_PYTHON%" set "CONSOLE_PYTHON=python.exe"

"%CONSOLE_PYTHON%" -m scripts.start_console
set "CONSOLE_EXIT=%ERRORLEVEL%"
popd
if not "%CONSOLE_EXIT%"=="0" pause
exit /b %CONSOLE_EXIT%
