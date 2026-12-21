# Trajectory data format

Each row represents one video frame for one delivery. The CSV header and
column order are:

```text
delivery_id,frame,time_sec,x,y,visible,bounce,confidence
```

## Rules

- Frame numbering starts at zero.
- `time_sec` is elapsed video time in seconds.
- `x` and `y` are pixel coordinates in the original video dimensions.
- The origin is the upper-left corner: X increases rightwards and Y increases
  downwards.
- Missing detections have blank `x` and `y` coordinates and `visible=0`.
- `visible` is binary (`0` or `1`); `bounce` is binary when annotated.
- Real evaluation files may omit `bounce` or leave it blank while bounce
  estimation is pending.
- A real delivery may mark an estimated bounce on an invisible frame. Keep
  `x` and `y` blank for that frame; estimated bounce coordinates stored in
  `bounce_results.json` are not detection ground truth or sequence inputs.
- `confidence` is between 0 and 1 inclusive, or blank when unavailable.
- The initial model input sequence is 10 frames; the initial prediction
  horizon is 5 frames.

`data/sample_trajectory.csv` is a clearly identified synthetic example with 30
frames. It is not measured or annotated match footage.

## Synthetic training dataset

`src/prediction/dataset.py` generates 2,000 reproducible deliveries by default
using seed 42, projectile motion, gravity, randomized release conditions and
pitch heights, bounce energy loss, and slight horizontal swing. Generated
deliveries contain 18–60 frames at 60 FPS in 1280x720 coordinates. Set `fps=30`
or `fps=60` to select the frame rate.

The generator writes the contract CSV to `data/synthetic/`, compressed NumPy
windows to `data/trajectories/`, and sample trajectory/bounce plots to
`outputs/graphs/`. Pass `csv_path`, `numpy_path`, and `graphs_dir` to
`generate_and_export_dataset` to select other locations, including mounted
Google Drive paths.

Windows use 10 input frames and 5 prediction frames. X and Y coordinates are
normalized to `[0, 1]` using the video width and height. Delivery IDs are split
into 70% training, 15% validation, and 15% testing partitions before windows
are created, preventing frames from one delivery from crossing partitions.
Short deliveries are right-padded with zero coordinates. `X_mask` and
`y_mask` mark visible coordinates, so missing detections and padding are ignored
instead of being interpreted as real zero-valued positions. Use
`masked_mean_squared_error` from `src/prediction/evaluate.py` to exclude missing
targets from evaluation. The exported NumPy file also includes each full
delivery padded to 60 frames with separate `padded_frame_mask` and
`padded_visibility_mask` arrays.

## Real evaluation deliveries

Use `load_real_deliveries(root_dir)` to scan a real-data folder recursively for
paired `trajectory.csv` and `metadata.json` files. Each CSV is validated with
its own width, height, and FPS. `create_real_evaluation_sequences` reuses the
same normalized sliding-window and padding helpers, but returns one real-only
evaluation collection rather than synthetic train/validation/test splits.
An 18-frame delivery produces four complete 10-input/5-target windows.
`visualize_real_deliveries` saves a per-delivery trajectory plot and detection
timeline, making missing frame gaps visible. Keep these outputs under
`outputs/real_evaluation/` and do not pass real evaluation data to the
synthetic dataset generator.

Video metadata is stored as JSON with `fps`, `width`, `height`, and
`total_frames`. The synthetic example is at `data/synthetic/metadata.json`.

## Bilal's integration function

The planned interface is:

```python
process_video(video_path, output_dir, delivery_id=1)
```

It returns a dictionary with these keys:

- `trajectory_csv`
- `metadata_json`
- `annotated_video`
- `bounce_results`
- `edge_results`
- `audio_waveform`

Optional outputs that are unavailable for a video may be `None`. The function
is a documented integration contract, not implemented in this setup step.
