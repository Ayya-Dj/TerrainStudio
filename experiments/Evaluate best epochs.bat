@echo off
rem Restarting repeats all 17 comparisons.
cd /d "%~dp0..\implementation"
echo This makes 17 comparisons, one after another, in two parts, and takes about
echo 1 hour 15 minutes.
echo.
echo Part 1 needs "base_model": "sd15" in implementation\settings.json. It now says:
findstr "base_model" settings.json
echo.
echo Press a key to start part 1, or close this window and change settings.json first.
pause >nul

rem Call bootstrap directly so a failed run cannot pause the batch.
set EVALUATE=powershell.exe -NoProfile -ExecutionPolicy Bypass -File bootstrap.ps1 evaluate
set SEEDS=31 47 73

@echo on
@rem  Part 1: Stable Diffusion 1.5
@rem  rank 4, learning rate 0.0003, 0.001, 0.003
%EVALUATE% --run 20261202-124632 --epoch 17 --evaluation_seeds %SEEDS%
%EVALUATE% --run 20261202-203739 --epoch 9 --evaluation_seeds %SEEDS%
%EVALUATE% --run 20261202-210937 --epoch 6 --evaluation_seeds %SEEDS%

@rem  rank 8, learning rate 0.0003, 0.001, 0.003
%EVALUATE% --run 20261202-075630 --epoch 17 --evaluation_seeds %SEEDS%
%EVALUATE% --run 20261202-084658 --epoch 11 --evaluation_seeds %SEEDS%
%EVALUATE% --run 20261202-092228 --epoch 1 --evaluation_seeds %SEEDS%

@rem  rank 16, learning rate 0.001, 0.003
%EVALUATE% --run 20261202-230119 --epoch 9 --evaluation_seeds %SEEDS%
%EVALUATE% --run 20261202-233449 --epoch 2 --evaluation_seeds %SEEDS%

@rem  rank 32, learning rate 0.001
%EVALUATE% --run 20261203-011801 --epoch 9 --evaluation_seeds %SEEDS%

@echo off
echo.
echo Part 1 is done. Part 2 needs the other base model. In implementation\settings.json
echo change   "base_model": "sd15"   to   "base_model": "sd21"   and save it.
echo Press a key when that is done.
pause >nul
echo.
echo implementation\settings.json now says:
findstr "base_model" settings.json
echo.
echo Press a key to start part 2, or close this window.
pause >nul

@echo on
@rem  Part 2: Stable Diffusion 2.1 base
@rem  rank 4, learning rate 0.0001, 0.0003, 0.003
%EVALUATE% --run 20261203-020131 --epoch 26 --evaluation_seeds %SEEDS%
%EVALUATE% --run 20261202-160304 --epoch 24 --evaluation_seeds %SEEDS%
%EVALUATE% --run 20261203-034101 --epoch 2 --evaluation_seeds %SEEDS%

@rem  rank 8, learning rate 0.0001, 0.0003
%EVALUATE% --run 20261202-093841 --epoch 26 --evaluation_seeds %SEEDS%
%EVALUATE% --run 20261202-104540 --epoch 26 --evaluation_seeds %SEEDS%

@rem  rank 16, learning rate 0.0001, 0.001
%EVALUATE% --run 20261203-035712 --epoch 26 --evaluation_seeds %SEEDS%
%EVALUATE% --run 20261203-050413 --epoch 9 --evaluation_seeds %SEEDS%

@rem  rank 32, learning rate 0.0001
%EVALUATE% --run 20261203-054334 --epoch 26 --evaluation_seeds %SEEDS%

@echo off
echo.
echo All 17 comparisons have been attempted. Change implementation\settings.json back
echo to   "base_model": "sd15"
pause
