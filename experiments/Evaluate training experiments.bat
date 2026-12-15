@echo off
rem Run separately from training to avoid skewing GPU timings.
cd /d "%~dp0"
"..\implementation\.runtime\env\Scripts\python.exe" -s evaluate_experiments.py
pause
