@echo off
rem Reboot before measuring cold load time to clear cached model files.
setlocal
cd /d "%~dp0.."
if not exist ".runtime\env\Scripts\python.exe" (
    echo Python is not installed in this folder yet. Double-click Start.bat once first, then run this again.
    pause
    exit /b 1
)
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONPATH=
set PYTHONHOME=
set HF_HUB_OFFLINE=1
set "HF_HOME=%CD%\.runtime\cache\huggingface"
".runtime\env\Scripts\python.exe" -s "%~dp0speed_test.py"
pause
