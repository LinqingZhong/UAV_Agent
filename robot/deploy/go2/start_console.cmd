@echo off
setlocal
pushd "%~dp0..\..\.." || exit /b 1
set "PYTHONPATH=src;robot"
set "PYTHONUTF8=1"
set "GO2_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%GO2_PY%" set "GO2_PY=python.exe"
"%GO2_PY%" -m robot_sdk.fleet --config robot\deploy\go2\fleet.json --port 8771
set "GO2_RESULT=%ERRORLEVEL%"
popd
if not "%GO2_RESULT%"=="0" pause
exit /b %GO2_RESULT%
