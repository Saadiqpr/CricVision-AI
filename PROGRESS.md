# Eight-hour project plan

Priorities: **P0** = required foundation, **P1** = core pipeline, **P2** =
integration and presentation. Deadlines are elapsed hours from the project
start.

| Done | Deadline | Priority | Owner | Deliverable |
| --- | --- | --- | --- | --- |
| [x] | Hour 1 | P0 | Saad + Bilal | Environment, branches, collaboration access, and shared CSV contract |
| [ ] | Hour 2 | P1 | Bilal | Video input/preprocessing and initial ball-detection experiment |
| [ ] | Hour 3 | P1 | Bilal | Frame-to-frame tracking and trajectory CSV export |
| [ ] | Hour 4 | P1 | Bilal | Bounce/edge analysis and annotated-video prototype |
| [x] | Hour 5 | P1 | Saad | Sequence dataset, train/validation split, and baseline model |
| [x] | Hour 6 | P1 | Saad | Train and evaluate short-horizon trajectory predictions |
| [ ] | Hour 7 | P2 | Saad + Bilal | Connect CV outputs to prediction and produce visual results |
| [ ] | Hour 8 | P2 | Saad + Bilal | Smoke test, document limitations, prepare final demonstration |

## Immediate setup checklist

- [ ] Saad: create/authenticate the private GitHub repository and push the
  `main`, `saad-dl`, and `bilal-cv` branches.
- [ ] Saad: invite Bilal as a repository collaborator.
- [ ] Bilal: clone the repository, switch to `bilal-cv`, and begin the Hour 2
  computer-vision tasks.
- [ ] Saad: switch to `saad-dl` and begin the Hour 5 prediction tasks once the
  shared data contract and CV output are agreed.

## Step 8: Attention and Transformer models

- [x] Saad: implement masked Attention-LSTM and Transformer encoder models.
- [x] Saad: integrate checkpoints, inference, and attention heatmap plotting.
- [x] Saad: run unit tests and one-epoch CPU smoke tests for both models.
- [x] Saad: train both new models in Colab on the existing synthetic splits
  using the same training budget as RNN/LSTM; do not retrain the existing
  checkpoints.
- [x] Saad: compare all four models and the constant-velocity baseline with
  pixel-space ADE/FDE (and MAE/RMSE).

Previously measured synthetic Colab baselines: RNN ADE/FDE **12.57/18.88 px**;
LSTM **14.26/20.54 px**; constant velocity **19.44/40.71 px**. The latest
real-world result is Transformer ADE **90.02 px** across five deliveries.

## Step 11: Trajectory video visualization

- [x] Saad: implement visibility-aware, past-only forecasts for all four models
  and the constant-velocity baseline.
- [x] Saad: export annotated MP4, slow-motion replay, and side-by-side PNG plots.
- [x] Saad: verify delivery selection, missing detections, bounce markers, and
  video output with tests.
- [ ] Saad: inspect outputs on the five real-world deliveries and tune the
  presentation if needed.

## Step 13: Gradio dashboard

- [x] Saad: build the five-tab responsive dashboard with saved-result discovery,
  cached checkpoint loading, video analysis, comparison, and trajectory views.
- [x] Saad: add DRS integration sections and upload processing
  status for the unavailable `process_video()` integration.
- [x] Saad: verify initialization without local checkpoints or delivery assets
  and test dynamic metrics discovery.
- [ ] Saad: run the dashboard against mounted Google Drive checkpoints and all
  five real deliveries.

## Step 14: DRS demonstrations and simulations

- [x] Saad: load saved UltraEdge audio, plots, and JSON results; calculate the
  audio-spike offset from the visual-contact interval and label unverified
  synchronization.
- [x] Saad: display the separate-match RGB-based Virtual Hot Spot output,
  reference image, selected region, frame, and timestamp without thermal or
  confirmed-contact claims.
- [x] Saad: implement an interactive Plotly 3D pitch with both wicket ends,
  masked observed positions, model predictions, bounce visibility, and replay;
  document that depth is illustrative and uncalibrated.
- [x] Saad: implement experimental image-space LBW wicket intersection with
  configurable stump alignment and explicit insufficient-data behavior.
- [x] Saad: keep Bilal's `process_video()` import optional and support initial
  semi-automatic tracking settings when the CV pipeline is available.
- [x] Saad: add regression tests and run the complete local suite.
- [ ] Saad + Bilal: verify the demonstrations against the actual Drive assets
  and the final CV pipeline interface; those files are not present locally.

## Step 15: Final Computer Vision integration

- [x] Saad: integrate Bilal's `process_video()` API and `tracking.json` anchor
  contract without replacing the reviewed trajectory workflow.
- [x] Saad: make Reviewed Delivery Mode the default and limit it to reviewed
  deliveries 01–05; retain all available model choices and the baseline.
- [x] Saad: isolate uploads under `outputs/experimental_uploads/`, report
  coverage plus detected/missing frames, and gate predictions below 50%
  coverage or without a sufficiently observed complete prediction window.
- [x] Saad: preserve invisible-frame masks and ignore null estimated bounce
  coordinates rather than treating them as observations.
- [x] Saad: preserve the UltraEdge, Virtual Hot Spot, 3D and LBW integrations;
  document that uploads and tracking are experimental.
- [x] Saad: consolidate OpenCV dependencies and document FFmpeg/ffprobe and
  private Google Colab launch steps.
- [x] Saad: run the complete local test suite and compile checks.
- [x] Saad: regenerate `cricvision_src.zip` with `app.py`, `src/`, and
  `requirements.txt`.
- [ ] Saad: commit and push Step 15 to `saad-dl`; do not merge to `main`.

The local workspace does not contain Bilal's Google Drive videos or the
trained checkpoint files, so real Drive playback and checkpoint compatibility
remain to be confirmed in Colab.

## Colab media-serving repair

- [x] Saad: stage images, audio, and videos in a dedicated local runtime cache;
  pass only that cache directory through Gradio `allowed_paths`.
- [x] Saad: return PIL images, validate PCM audio, transcode/verify H.264
  yuv420p video, and provide inline player fallbacks for small media.
- [x] Saad: use the combined Hot Spot image when no separate reference frame
  exists; automatically load trajectory analytics and adjust its frame range.
- [x] Saad: default to Transformer and refine the navy/emerald sports analytics
  styling without changing the saved metrics or model calculations.
- [x] Saad: test actual Gradio media responses, including HTTP status, content
  type, body bytes, and denial of direct Drive-file access.
- [x] Saad: regenerate `cricvision_src.zip` with the media cache and browser
  playback fixes.
- [x] Saad: commit and push the media repair to `saad-dl`.

## Final refinement — offline cricket analytics UI

- [x] Saad: checkpoint the existing Windows/offline source on `saad-dl`;
  downloaded media and trained weights remain Git-ignored.
- [x] Saad: inspect the current Gradio sections, shared CV pipeline contract,
  media cache, model analytics, and 3D/LBW visualization APIs.
- [x] Saad: redesign the six-section navigation, dashboard analytics,
  responsive cards, readiness states, and shared active-video context.
- [x] Saad: extend Match Analysis with per-video frame selection, manual
  original-pixel anchors, review-data preservation, and isolated uploads.
- [x] Saad: combine model metrics, trajectory, coordinate, pixel-error, and
  attention visualizations in AI Laboratory.
- [x] Saad: retain the broadcast-style 3D cricket scene and front-facing
  illustrative wicket simulation.
- [x] Saad: add active-video UltraEdge and manual RGB Hot Spot workflows while
  retaining the separate saved demonstrations.
- [x] Saad: run the full 61-test suite, including silent-audio and invalid-video
  handling; inspect dashboard sections and media, and restart privately on
  `127.0.0.1:7860` with an HTTP 200 response.
