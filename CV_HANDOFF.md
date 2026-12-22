# CricVision AI • Bilal → Saad

Run from the repository root. Use Python 3.10+, FFmpeg with libx264 and ffprobe on PATH. Colab normally includes the system tools.

```bash
python -m pip install -r requirements-cv.txt
python -m unittest discover -s tests -p test_cv.py -v
```

## Dashboard callback

```python
import json, tempfile
from pathlib import Path
from src.computer_vision.pipeline import process_video

def analyze_upload(path, delivery_id=1):
    folder = tempfile.mkdtemp(prefix="cricvision-")
    files = process_video(path, folder, delivery_id)
    meta = json.loads(Path(files["metadata_json"]).read_text())
    return files, meta
```

Pass a local path from Gradio. Keep the output folder alive until previews and downloads finish. Use a new folder per request. A run can replace generated files in that folder. Read only returned paths. A missing optional result is None. Bad input raises an error. Surface metadata warnings and check trajectory quality before inference.

| Key | Output |
|---|---|
| trajectory_csv | trajectory.csv |
| metadata_json | metadata.json |
| annotated_video | annotated_video.mp4, silent H.264 review copy at nominal fps |
| bounce_results | bounce_results.json, null bounce_frame when undetermined |
| edge_results | edge_results.json, experimental audio peaks when audio is available |
| audio_waveform | audio_waveform.png |
| virtual_hotspot | virtual_hotspot.png, a separate manually selected illustration, otherwise None |

## Manual contact illustration

Only for the original Hatfield pull shot WebM reviewed by Bilal, use the following example in the callback before calling process_video. Leave the setting absent for all other videos unless a user selects their own region.

```python
(Path(folder)/"tracking.json").write_text('{"hotspot":{"frame":99,"x":500,"y":405}}')
```

For combined options, add hotspot alongside anchors and color in the same JSON object. The comparison PNG and hotspot_results.json are written for valid inputs. Neither confirms contact. The separate existing files under outputs/virtual_hotspot and outputs/ultraedge can be shown directly for the demo. Never attach either to an unrelated delivery.

Automatic tracking remains experimental. In Bilal’s original batch the standalone tracker selected 20/93 frames. The later notebook-only alternative was rejected after comparing with reviewed positions. Prefer reviewed data for demo playback. Use a fresh Colab session to clear any monkey patch.

The CSV contains delivery_id,frame,time_sec,x,y,visible,bounce,confidence. Frames start at zero. The origin is top left in source pixels. Missing coordinates and uncalibrated confidence are blank. Preserve the mask. Exclude future bounce information from predictor inputs. Use original timestamps for audio alignment on variable-rate clips. For the reconstructed clips, 30 fps is assigned playback timing. No physical speed can be inferred from it alone.

## Review modes

- Automatic mode uses LAB red/pink or HSV yellow masks, median background and a three-frame motion check. A Kalman forecast gates detections. Forward-backward Lucas–Kanade adds evidence when a detection is close. Predictions alone never create a visible row. Reversal near the lower part of the image is a bounce hypothesis. Repeated misses require manual recovery.
- For manual initialization, put tracking.json in the new output directory before calling process_video. Example format only, using hypothetical 640×360 points
```json
{"color":"red","anchors":{"2":[420,65],"3":[395,105],"7":null}}
```
Use actual original-pixel coordinates from two consecutive clear frames. Add new pairs after occlusion or a sharp turn. Null marks a known miss. Color may be auto, red or yellow. Omit bounce_frame for estimation, specify an integer for a reviewed estimate or null to suppress. Remove tracking.json for automatic mode. An anchor is a manual observation.
- For the five already reviewed deliveries, use the existing outputs directly or call use_reviewed_csv as demonstrated in the notebook. This is a replay of reviewed coordinates. Only use the matching raw clip. It checks IDs and lengths but cannot verify scene identity.
- Short single deliveries with fixed camera and visible ball are the target. The tracker buffers reduced frames in memory. Do not pass full matches. Inspect for false positives on equipment or clothing. Preview lines stop at missing frames. The automatic detector uses the clip background and future frames in initialization, so it is offline. Split prediction evaluation by delivery.
- WAV-like spikes in the source audio are candidate events. Clock offsets are estimated from media timestamps. Physical propagation delay and contact remain unverified. Edge type is undetermined. The separate RGB overlay is a manual illustration only. Keep the existing UltraEdge and Virtual Hot Spot examples separate from the silent deliveries.

## Bilal's branch

Copy the package contents into a local checkout of CricVision-AI on bilal-cv. Preserve any existing notebook and merge the included integration cells into it if needed. Check the changes before committing.

```bash
git switch bilal-cv
git status --short
git add src/computer_vision/*.py tests/test_cv.py requirements-cv.txt CV_HANDOFF.md notebooks/01_Bilal_ComputerVision.ipynb
git diff --cached --stat
git commit -m "feat(cv): add video processing API, reviewed replay and integration tests"
git push -u origin bilal-cv
git rev-parse --short HEAD
```

Send Saad the resulting commit ID. Exclude raw footage, private paths, credentials and generated output files from Git.
