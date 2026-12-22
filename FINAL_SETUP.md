# CricVision AI - Windows Offline Setup

This guide is for running the submitted CricVision AI dashboard on a Windows
laptop with the downloaded demonstration files. It does not train models or
require Google Colab. The dashboard runs locally on `127.0.0.1:7860`; public
sharing is disabled.

## 1. Get the project

Clone the repository, then enter its folder:

```powershell
git clone https://github.com/Saadiqpr/CricVision-AI.git
Set-Location CricVision-AI
```

Use the `main` branch for the submission. If you already have a clone, update
it with `git switch main` followed by `git pull`.

Install Python 3.12 (64-bit) and make sure the Python launcher (`py`) is
available in PowerShell. Install FFmpeg, including `ffmpeg.exe` and
`ffprobe.exe`, and add their containing folder to `PATH`. For example, with
Windows Package Manager:

```powershell
winget install --id Gyan.FFmpeg --exact
```

Restart PowerShell after installation and verify:

```powershell
py -3.12 --version
ffmpeg -version
ffprobe -version
```

## 2. Install Python dependencies

Run these commands from the repository root. The CPU-only PyTorch wheels keep
inference on the laptop CPU and avoid installing a CUDA runtime:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, either allow activation for the
current terminal with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy
RemoteSigned` or call the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The dependency installation requires internet access. Once installed, the
dashboard uses the local environment and project files; it does not fetch
assets or checkpoints from Google Drive.

## 3. Place the downloaded demonstration assets

Copy the downloaded files into the following paths, preserving the folder and
file names. These videos, checkpoints, and generated results are intentionally
excluded from Git; obtain them through the team's approved file-sharing
location.

```text
CricVision-AI/
+-- data/
|   +-- raw_videos/
|       +-- delivery_01.mp4
|       +-- delivery_02.mp4
|       +-- delivery_03.mp4
|       +-- delivery_04.mp4
|       +-- delivery_05.mp4
+-- outputs/
    +-- delivery_01/trajectory.csv
    +-- delivery_02/trajectory.csv
    +-- delivery_03/trajectory.csv
    +-- delivery_04/trajectory.csv
    +-- delivery_05/trajectory.csv
    +-- trained_models/
    |   +-- rnn.pt
    |   +-- lstm.pt
    |   +-- attention_lstm_best.pt
    |   +-- transformer_best.pt
    +-- ultraedge/
    |   +-- original_audio.wav
    |   +-- audio_waveform.png
    |   +-- spike_detection.png
    |   +-- edge_results.json
    +-- virtual_hotspot/
        +-- virtual_hotspot.png
        +-- hotspot_results.json
```

Keep each delivery's `trajectory.csv` in its matching `outputs/delivery_XX/`
folder. If available, put that delivery's `metadata.json` and
`bounce_results.json` beside the CSV. These files support trajectory details
and estimated bounce display.

Optional comparison charts and saved analytics go in `outputs/graphs/`, for
example:

```text
outputs/graphs/
+-- real_evaluation_results.csv
+-- real_model_comparison.csv
+-- step8_synthetic_test_metrics.csv
```

The launcher checks that all four checkpoints, five videos, five trajectory
CSVs, and the listed UltraEdge and Virtual Hot Spot files exist. It reports
missing paths before starting. Do not put private credentials, unrelated match
footage, or generated uploads into Git.

## 4. Start and use the dashboard

Double-click `run_app.bat`, or start it from PowerShell:

```powershell
.\run_app.bat
```

The launcher verifies the virtual environment dependencies, FFmpeg tools, and
required assets; disables CUDA; then starts the dashboard privately at:

```text
http://127.0.0.1:7860
```

Keep the launcher window open while using the app. To stop it, focus that
window and press `Ctrl+C`. The application does not enable Gradio public
sharing. Reviewed deliveries remain the default; experimental uploads and
their outputs are kept separate from reviewed datasets.

## Troubleshooting

- **Python or dependencies missing:** run the installation commands again
  from the project root and confirm `.venv\Scripts\python.exe` exists.
- **FFmpeg/ffprobe missing:** install FFmpeg, add its `bin` folder to `PATH`,
  restart PowerShell, and check both version commands.
- **Required asset missing:** compare the launcher's reported path with the
  asset layout above. Preserve the exact filenames and folder names.
- **A model is unavailable:** confirm its `.pt` file is in
  `outputs/trained_models/`. Checkpoints are loaded on CPU; do not retrain or
  rename them.
- **Port 7860 is busy:** close the other local dashboard using that port, then
  run `run_app.bat` again.
- **Do not commit assets:** `data/raw_videos/`, `outputs/`, model weights,
  virtual environments, and generated files are excluded by `.gitignore`.
