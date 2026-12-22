@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo ERROR: Project virtual environment not found at .venv.
    echo Create it and install the project dependencies before running this launcher.
    pause
    exit /b 1
)

"%PYTHON%" -c "import cv2, gradio, matplotlib, numpy, pandas, PIL, plotly, scipy, sklearn, torch" >nul 2>&1
if errorlevel 1 (
    echo ERROR: Required dashboard dependencies are missing from .venv.
    echo Install the compatible dependencies before running offline:
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo ERROR: FFmpeg is required and must be available on PATH.
    pause
    exit /b 1
)
where ffprobe >nul 2>&1
if errorlevel 1 (
    echo ERROR: ffprobe is required and must be available on PATH.
    pause
    exit /b 1
)

set "MISSING_ASSETS="
for %%F in (
    "outputs\trained_models\rnn.pt"
    "outputs\trained_models\lstm.pt"
    "outputs\trained_models\attention_lstm_best.pt"
    "outputs\trained_models\transformer_best.pt"
    "data\raw_videos\delivery_01.mp4"
    "data\raw_videos\delivery_02.mp4"
    "data\raw_videos\delivery_03.mp4"
    "data\raw_videos\delivery_04.mp4"
    "data\raw_videos\delivery_05.mp4"
    "outputs\delivery_01\trajectory.csv"
    "outputs\delivery_02\trajectory.csv"
    "outputs\delivery_03\trajectory.csv"
    "outputs\delivery_04\trajectory.csv"
    "outputs\delivery_05\trajectory.csv"
    "outputs\ultraedge\original_audio.wav"
    "outputs\ultraedge\audio_waveform.png"
    "outputs\ultraedge\spike_detection.png"
    "outputs\ultraedge\edge_results.json"
    "outputs\virtual_hotspot\virtual_hotspot.png"
    "outputs\virtual_hotspot\hotspot_results.json"
) do (
    if not exist "%%~F" (
        echo Missing required asset: %%~F
        set "MISSING_ASSETS=1"
    )
)
if defined MISSING_ASSETS (
    echo ERROR: Restore the listed downloaded assets into this project.
    pause
    exit /b 1
)

set "CRICVISION_PROJECT_DIR=%~dp0"
set "CUDA_VISIBLE_DEVICES="
"%PYTHON%" -c "import torch; print('PyTorch', torch.__version__, '- dashboard inference: CPU')"
"%PYTHON%" -m app
exit /b %ERRORLEVEL%
