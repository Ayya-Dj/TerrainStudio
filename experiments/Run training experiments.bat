@echo off
rem Restarting launches all 40 runs again.
cd /d "%~dp0..\implementation"
echo This trains 40 LoRAs, one after another, and takes about 25 hours.
echo Press a key to start, or close this window.
pause >nul

rem Call bootstrap directly so a failed run cannot pause the batch.
set TRAIN=powershell.exe -NoProfile -ExecutionPolicy Bypass -File bootstrap.ps1 train --epochs 30 --patience 3 --training_seed 1080915

@echo on
@rem  Stable Diffusion 1.5
%TRAIN% --base_model sd15 --rank 4 --learning_rate 0.0001
%TRAIN% --base_model sd15 --rank 4 --learning_rate 0.0003
%TRAIN% --base_model sd15 --rank 4 --learning_rate 0.001
%TRAIN% --base_model sd15 --rank 4 --learning_rate 0.003
%TRAIN% --base_model sd15 --rank 4 --learning_rate 0.01

%TRAIN% --base_model sd15 --rank 8 --learning_rate 0.0001
%TRAIN% --base_model sd15 --rank 8 --learning_rate 0.0003
%TRAIN% --base_model sd15 --rank 8 --learning_rate 0.001
%TRAIN% --base_model sd15 --rank 8 --learning_rate 0.003
%TRAIN% --base_model sd15 --rank 8 --learning_rate 0.01

%TRAIN% --base_model sd15 --rank 16 --learning_rate 0.0001
%TRAIN% --base_model sd15 --rank 16 --learning_rate 0.0003
%TRAIN% --base_model sd15 --rank 16 --learning_rate 0.001
%TRAIN% --base_model sd15 --rank 16 --learning_rate 0.003
%TRAIN% --base_model sd15 --rank 16 --learning_rate 0.01

%TRAIN% --base_model sd15 --rank 32 --learning_rate 0.0001
%TRAIN% --base_model sd15 --rank 32 --learning_rate 0.0003
%TRAIN% --base_model sd15 --rank 32 --learning_rate 0.001
%TRAIN% --base_model sd15 --rank 32 --learning_rate 0.003
%TRAIN% --base_model sd15 --rank 32 --learning_rate 0.01

@rem  Stable Diffusion 2.1 base
%TRAIN% --base_model sd21 --rank 4 --learning_rate 0.0001
%TRAIN% --base_model sd21 --rank 4 --learning_rate 0.0003
%TRAIN% --base_model sd21 --rank 4 --learning_rate 0.001
%TRAIN% --base_model sd21 --rank 4 --learning_rate 0.003
%TRAIN% --base_model sd21 --rank 4 --learning_rate 0.01

%TRAIN% --base_model sd21 --rank 8 --learning_rate 0.0001
%TRAIN% --base_model sd21 --rank 8 --learning_rate 0.0003
%TRAIN% --base_model sd21 --rank 8 --learning_rate 0.001
%TRAIN% --base_model sd21 --rank 8 --learning_rate 0.003
%TRAIN% --base_model sd21 --rank 8 --learning_rate 0.01

%TRAIN% --base_model sd21 --rank 16 --learning_rate 0.0001
%TRAIN% --base_model sd21 --rank 16 --learning_rate 0.0003
%TRAIN% --base_model sd21 --rank 16 --learning_rate 0.001
%TRAIN% --base_model sd21 --rank 16 --learning_rate 0.003
%TRAIN% --base_model sd21 --rank 16 --learning_rate 0.01

%TRAIN% --base_model sd21 --rank 32 --learning_rate 0.0001
%TRAIN% --base_model sd21 --rank 32 --learning_rate 0.0003
%TRAIN% --base_model sd21 --rank 32 --learning_rate 0.001
%TRAIN% --base_model sd21 --rank 32 --learning_rate 0.003
%TRAIN% --base_model sd21 --rank 32 --learning_rate 0.01

@echo off
echo.
echo All 40 runs have been attempted. Next: "Evaluate training experiments.bat".
pause
