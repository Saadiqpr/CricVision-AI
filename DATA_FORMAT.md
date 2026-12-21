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
- `visible` and `bounce` are binary values (`0` or `1`).
- `confidence` is between 0 and 1 inclusive, or blank when unavailable.
- The initial model input sequence is 10 frames; the initial prediction
  horizon is 5 frames.

`data/sample_trajectory.csv` is a clearly identified synthetic example with 30
frames. It is not measured or annotated match footage.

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
