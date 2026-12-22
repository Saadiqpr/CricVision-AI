# CricVision AI — Intelligent Cricket Ball Tracking

CricVision AI is a university computer-vision project to track a cricket ball
through video and predict its short-term trajectory. The repository defines
the shared data contract, synthetic and real-data sequence pipelines, four
trajectory-prediction models, and an experimental computer-vision upload path.
The dashboard defaults to the five reviewed deliveries; new uploads are isolated
from those datasets and predictions are gated on tracking quality.

## Research question

Can a computer-vision pipeline track a cricket ball in broadcast-style video
well enough for a sequence model to predict its next five positions and
identify bounce events?

## Technologies

Python, OpenCV, NumPy, pandas, SciPy, scikit-learn, PyTorch, torchvision,
Ultralytics, Matplotlib, Plotly, Gradio, Jupyter, and ipykernel.

## Team responsibilities

- **Saad:** deep learning, trajectory prediction, and the Gradio interface.
- **Bilal:** computer vision, ball detection, and tracking.

## Architecture

- `src/computer_vision/`: preprocessing, detection, tracking, bounce, and edge
  analysis.
- `src/prediction/`: trajectory dataset, masked training, evaluation, and inference.
- `src/models/`: vanilla RNN, LSTM, additive Attention-LSTM, and Transformer
  encoder trajectory models.
- `src/visualization/`: 2D trajectory, 3D simulation, and LBW visualizations.
- `app.py`: Gradio dashboard for delivery analysis, model results, trajectories,
  and clearly qualified DRS demonstrations.
- `notebooks/`: separate CV, deep-learning, and integration workspaces.
- `data/`: raw and processed data locations plus the shared trajectory example.
- `weights/`, `results/`, `tests/`, and `docs/`: model outputs, results, tests,
  and project documentation.

Bilal's integrated processing entry point is:

```python
process_video(video_path, output_dir, delivery_id=1)
```

It returns a dictionary with `trajectory_csv`, `metadata_json`,
`annotated_video`, `bounce_results`, `edge_results`, and `audio_waveform`.
Unavailable optional outputs may be `None`. The dashboard imports this
function optionally and saves each upload under a new
`outputs/experimental_uploads/<id>/` directory. Semi-automatic initialization
uses the `tracking.json` anchors documented in [CV_HANDOFF.md](CV_HANDOFF.md).
See [DATA_FORMAT.md](DATA_FORMAT.md) for the CSV and metadata contract.

## Installation

Create and activate the project environment in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the lightweight local development dependencies:

```powershell
python -m pip install numpy pandas opencv-python Pillow scipy matplotlib scikit-learn plotly gradio jupyter ipykernel
```

The complete dependency list is in `requirements.txt`. The lightweight local
install above omits PyTorch, torchvision, and Ultralytics. Install a PyTorch
build suitable for the local or Colab runtime before using the model pipeline;
install torchvision and Ultralytics when those components are needed.

For offline Windows execution, keep the downloaded checkpoints and demonstration
assets in the ignored `outputs/` and `data/raw_videos/` folders, then launch:

```powershell
.\run_app.bat
```

The launcher uses the project `.venv`, checks required assets and FFmpeg,
disables CUDA, and starts the dashboard on `127.0.0.1:7860` with no public
Gradio share link. It does not install packages or access the network. Create
the environment and install compatible dependencies before first use; the
installed CPU PyTorch environment can run the downloaded checkpoints without
retraining. Double-click `run_app.bat` or run it from PowerShell.

The project root defaults to the directory containing `app.py`; no
Colab-specific path is needed. `CRICVISION_PROJECT_DIR` remains an optional
override for Colab or other deployments. Checkpoints and result CSVs are
discovered under `outputs/`; absent files are shown as unavailable. Models are
loaded lazily, cached, and explicitly mapped to CPU for dashboard inference.

## Git workflow

Use `main` for the shared baseline, `saad-dl` for Saad's work, and `bilal-cv`
for Bilal's work. Start from the branch assigned to you and keep changes scoped
to your contribution:

```powershell
git switch saad-dl
# Bilal: git switch bilal-cv
git pull
git add <your-files>
git commit -m "Describe your change"
git push
```

Integrate work into `main` through a reviewed pull request. Do not commit raw
videos, credentials, generated results, or trained model weights.

## Google Colab workflow

1. Open the relevant notebook in Colab or upload it from this repository.
2. Select a GPU runtime if training requires one.
3. Clone the repository or upload the notebook and data needed for your task.
4. Install the project dependencies in the notebook runtime; install the
   PyTorch build suitable for the selected Colab runtime and then install
   `ultralytics` if required.
5. Save notebooks, metrics, and small reproducible examples back to your
   feature branch. Keep large datasets and model weights out of Git.

### Sequence model training and comparison

The existing compressed dataset at
`data/trajectories/trajectory_sequences.npz` contains `X_*`, `y_*`,
`X_mask_*`, and `y_mask_*` arrays for training, validation, and testing. Use
`load_npz_splits` from `src/prediction/train.py` and train each architecture
with `train_model`; checkpoints, loss history, and comparison plots can be
saved to mounted Google Drive paths. Inputs and targets are normalized pixel
coordinates. Visibility masks are passed as model features and exclude
missing targets from loss and evaluation. Real deliveries remain a separate
evaluation set and must not be added to synthetic training splits.

`predict_trajectory` accepts ten pixel-coordinate observations, their
visibility mask, and the video's width and height. It returns five future
positions in that video's pixel coordinates, including when a delivery uses
a resolution different from the synthetic training videos.

The RNN, LSTM, Attention-LSTM, and Transformer share the same training
pipeline and split arrays so their training budgets and pixel-space metrics
can be compared fairly. Both attention models expose `attention_weights`;
`plot_attention_heatmap` saves Attention-LSTM temporal weights or a selected
Transformer layer/head for visualization.

`src/visualization/trajectory.py` provides `prepare_delivery_predictions`,
`plot_model_comparison`, `annotate_trajectory_video`, and
`visualize_delivery`. Pass loaded model instances and `"baseline"` in the
predictor mapping, select a delivery ID, and provide the source video and
trajectory CSV or DataFrame. It automatically chooses the forecast origin with
the most visible targets among complete five-frame horizons; pass
`origin_frame` to select one manually. Comparison images use a readable 2x3
layout and report pixel-space ADE. Annotated MP4 export requires FFmpeg with
`libx264` and uses browser-compatible `yuv420p`; slow-motion factors from 1x to
8x are supported. Estimated bounce markers appear only from the bounce frame
onward, using the frame in `bounce_results.json` or the trajectory CSV.

### Gradio dashboard

The six-section dashboard provides **Dashboard**, **Match Analysis**,
**AI Laboratory**, **Hawk-Eye Simulation**, **UltraEdge**, and
**Virtual Hot Spot** views. Dashboard cards report delivery/frame/model counts,
mean ADE, visibility, runtime readiness, model ranking, and recent analysis
history. Match Analysis is the source of a shared active-video selection;
frame previews and image clicks support original-pixel, semi-automatic ball
anchors. AI Laboratory combines model comparisons with trajectory, X/Y,
per-frame pixel-error, and attention visualizations. The Hawk-Eye view includes
the interactive approximate 3D trajectory and clearly experimental LBW
illustration.

Match Analysis opens in **Reviewed Delivery Mode (Default)** and uses only
available reviewed deliveries 01–05. **Experimental Video Upload** calls Bilal's
`process_video(video_path, output_dir, delivery_id=1)` and stores results in a
unique upload folder; it never writes into the reviewed delivery folders.
Tracking coverage and detected/missing frame IDs are calculated from the
returned trajectory CSV. Upload predictions are suppressed below 50% coverage,
or when no complete 10-input/5-output window has at least five visible input
frames and a visible comparison target. This is a conservative experimental
quality gate, not a validated accuracy threshold. Automatic tracking achieved
21.51% coverage on Bilal's reference clip and should not be treated as reliable.
Semi-automatic initialization accepts two consecutive original-pixel anchors,
and still applies the same coverage/window checks.

The saved UltraEdge and separate-match Virtual Hot Spot demonstrations remain
available independently. Both sections also offer active-video workflows:
audio-spike analysis is isolated under `outputs/active_video_demos/` and is
explicitly not contact confirmation; manual RGB Hot Spot replay uses a clicked
region with approximate optical-flow tracking and Gaussian highlighting. It is
not thermal imaging, automated contact detection, or proof of impact.

Real evaluation metrics and synthetic test metrics remain separate. The dashboard reads
`outputs/delivery_*/trajectory.csv`, metadata and bounce files,
`outputs/trained_models/`, and the documented metrics CSVs under
`outputs/graphs/`. Missing metrics, checkpoints, or video-analysis outputs are
reported as unavailable rather than replaced with sample values.

For Google Drive, set `CRICVISION_PROJECT_DIR` to the mounted
`CricVision-AI` directory before importing `app.py`. FFmpeg and ffprobe must be
available on `PATH` for upload previews and media timing. The app always starts
with `share=False`; public sharing is disabled.

The dashboard stages approved display media in a content-addressed runtime
cache under the system temporary directory. Gradio receives only that cache
directory in `allowed_paths`; it never receives the Google Drive project root.
Images are decoded to PIL before display. Audio is validated as PCM WAV, and
videos are verified or transcoded to H.264/yuv420p. Small media also has an
inline data-URI fallback for private proxy sessions. The browser-facing
`/gradio_api/file=` route is covered by tests for HTTP status, response body,
and audio/video content types.

#### Colab installation and launch

Mount Drive. Keep the application files on Colab's local runtime and the
datasets, reviewed deliveries, and trained weights on Drive:

```python
from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path
APP_DIR = Path("/content/CricVision_Final")
PROJECT_DIR = Path("/content/drive/MyDrive/CricVision-AI")
APP_DIR.mkdir(parents=True, exist_ok=True)
```

If you are relaunching from the regenerated archive, first copy
`cricvision_src.zip` into the Drive project folder:

```python
import zipfile
with zipfile.ZipFile(PROJECT_DIR / "cricvision_src.zip") as archive:
    archive.extractall(APP_DIR)
```

Install FFmpeg and the requirements bundled with the application:

```bash
!apt-get -qq update && apt-get -qq install -y ffmpeg
!python -m pip install -r /content/CricVision_Final/requirements.txt
```

Launch privately, then display the Colab port proxy in a separate cell:

```python
import os
import sys
os.environ["CRICVISION_PROJECT_DIR"] = str(PROJECT_DIR)
sys.path.insert(0, str(APP_DIR))

from app import launch_dashboard
launch_dashboard(
    PROJECT_DIR,
    server_name="0.0.0.0",
    server_port=7860,
    prevent_thread_lock=True,
)
```

```python
from google.colab import output
output.serve_kernel_port_as_iframe(7860, height=1000)
```

Install a PyTorch build suitable for the selected Colab runtime before the
requirements file if Colab's preinstalled build is not appropriate. Keep
uploads and generated results in the mounted Drive project folder. The launch
helper sets `share=False` and allows access only to the local media cache.

The DRS tab reads the separate `outputs/ultraedge/` folder for
`original_audio.wav`, `audio_waveform.png`, `spike_detection.png`, and
`edge_results.json`. Audio-visual timing is compared to the nearest edge of
`visual_contact_time_range`; a missing or false
`synchronization_verified` flag is explicitly shown as unverified. The
dashboard reports saved analysis fields as supplied and does not infer
confirmed contact.

Virtual Hot Spot assets belong to a separate match and are read from
`outputs/virtual_hotspot/` (`virtual_hotspot.png` and
`hotspot_results.json`), independent of the delivery selectors. The original
reference image may be supplied by a path in that JSON or as
`original_frame.png`/`original.png` in the folder. To extract it from the
separate match video, set `CRICVISION_HOTSPOT_VIDEO` to that video's path; the
JSON should include `reference_frame` or `timestamp_sec`. The UI labels this
as an RGB-based simulation with manual region selection and Gaussian
highlighting—not genuine thermal detection or confirmed contact.

The Plotly 3D trajectory maps normalized image coordinates onto a pitch for an
interactive, replayable illustration. Depth is illustrative and is not
calibrated physical depth. The experimental LBW panel uses configurable
normalized image-space wicket alignment and reports only a simulated hit,
miss, or insufficient data. It is not an official decision and has no
validated accuracy. Both demonstrations are kept separate from validated
model metrics.

## Project status

See [PROGRESS.md](PROGRESS.md) for the initial eight-hour plan.
