@echo off
rem Keep the browser tab visible for accurate render times.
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
set "GRADIO_ANALYTICS_ENABLED=False"
".runtime\env\Scripts\python.exe" -s "%~dp0render_test.py" generate
if errorlevel 1 (
    echo Making the heightmaps stopped with an error.
    pause
    exit /b 1
)
".runtime\env\Scripts\python.exe" -s "%~dp0render_test.py" render
pause
