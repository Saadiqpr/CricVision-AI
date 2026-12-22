"""CricVision AI integration entry point for short, single-delivery clips."""

import csv
import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np
from . import preprocessing as prep
from . import detection, tracking, bounce

HEADER = "delivery_id,frame,time_sec,x,y,visible,bounce,confidence".split(",")


def render(path, out, pts, hit, fps, w, h):
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "preview.mp4"
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("No MP4 encoder")
        try:
            for i, frame in enumerate(prep.frames(path)):
                for j in range(max(1, i - 35), i + 1):
                    if pts[j - 1] and pts[j]:
                        cv2.line(
                            frame, pts[j - 1], pts[j], (0, 210, 255), 2, cv2.LINE_AA
                        )
                if pts[i]:
                    cv2.circle(frame, pts[i], max(7, w // 60), (30, 230, 60), 2)
                if hit is not None and i >= hit and pts[hit]:
                    cv2.drawMarker(
                        frame, pts[hit], (0, 0, 255), cv2.MARKER_CROSS, 20, 3
                    )
                label = f"CricVision AI | {i}" + (
                    " | missing" if pts[i] is None else ""
                )
                if hit is not None and i >= hit:
                    label += f" | est. bounce {hit}"
                for ink, weight in [(0, 3), (255, 1)]:
                    cv2.putText(
                        frame,
                        label,
                        (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (ink, ink, ink),
                        weight,
                        cv2.LINE_AA,
                    )
                writer.write(frame)
        finally:
            writer.release()
        dst = out / "annotated_video.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(raw),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dst),
            ],
            check=True,
        )
        if sum(1 for _ in prep.frames(dst)) != len(pts):
            raise ValueError("Preview frame count mismatch")
        return str(dst)


def process_video(video_path, output_dir, delivery_id=1):
    """Use a separate directory for each run. Optional tracking.json belongs in that directory."""
    path = Path(video_path).resolve()
    out = Path(output_dir).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    out.mkdir(parents=True, exist_ok=True)
    if path == out / "annotated_video.mp4":
        raise ValueError("Use a separate output folder")
    settings = out / "tracking.json"
    cfg = json.loads(settings.read_text()) if settings.exists() else {}
    color = cfg.get("color", "auto")
    if color not in ("auto", "red", "yellow"):
        raise ValueError("Use red, yellow or auto")
    samples = []
    for frame in prep.frames(path):
        if not samples:
            h, w = frame.shape[:2]
        samples.append(prep.small(frame))
    n = len(samples)
    if not n:
        raise ValueError("No readable frames")
    fps, times, start = prep.timing(path, n)
    sh, sw = samples[0].shape[:2]
    scale = np.array([w / sw, h / sh], np.float32)
    idx = np.linspace(0, n - 1, min(21, n), dtype=int)
    bg = np.median([samples[i] for i in idx], axis=0).astype("uint8")
    bg = prep.preprocess_frame(bg)[0]
    history, gray = [], []
    for image in samples:
        blur, g = prep.preprocess_frame(image)
        history.append(detection.candidates(blur, bg, color))
        gray.append(g)
    del samples
    manual = {}
    for key, p in cfg.get("anchors", {}).items():
        i = int(key)
        if not 0 <= i < n or (
            p is not None and not (len(p) == 2 and 0 <= p[0] < w and 0 <= p[1] < h)
        ):
            raise ValueError(f"Invalid anchor at {i}")
        manual[i] = None if p is None else np.array(p, np.float32) / scale
    xy, source = tracking.track(history, gray, manual)
    points = [
        (
            None
            if p is None
            else tuple(map(int, np.clip(np.rint(p * scale), 0, [w - 1, h - 1])))
        )
        for p in xy
    ]
    hit = cfg.get("bounce_frame", bounce.estimate(points, h))
    if hit is not None and (type(hit) != int or not 0 <= hit < n):
        raise ValueError("Invalid bounce frame")
    pt = points[hit] if hit is not None else None
    result = {
        key: None
        for key in (
            "trajectory_csv",
            "metadata_json",
            "annotated_video",
            "bounce_results",
            "edge_results",
            "audio_waveform",
            "virtual_hotspot",
        )
    }
    csv_path = out / "trajectory.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for i, p in enumerate(points):
            writer.writerow(
                [
                    delivery_id,
                    i,
                    round(float(times[i]), 8),
                    *(p or (None, None)),
                    int(p is not None),
                    int(i == hit),
                    None,
                ]
            )
    result["trajectory_csv"] = str(csv_path)
    info = dict(
        delivery_id=delivery_id,
        bounce_frame=hit,
        time_sec=None if hit is None else float(times[hit]),
        x=pt[0] if pt else None,
        y=pt[1] if pt else None,
        confidence=None,
        estimated=hit is not None,
        method=(
            "manual review" if "bounce_frame" in cfg else "vertical reversal heuristic"
        ),
    )
    meta = dict(
        delivery_id=delivery_id,
        width=w,
        height=h,
        total_frames=n,
        fps=fps,
        fps_source="Playback rate, capture rate unverified",
        timestamp_source=(
            "frame PTS relative to first frame" if start is not None else "frame / fps"
        ),
        tracking_method=(
            "reviewed replay"
            if len(manual) == n
            else ("semi-automatic" if manual else "automatic")
        ),
        observation_source=source,
        visible_frames=sum(p is not None for p in points),
        bounce_status="Estimated" if hit is not None else "Undetermined",
        warnings=[],
    )
    if not manual and sum(p is not None for p in points) < n / 2:
        meta["warnings"].append(
            "Sparse automatic track. Inspect the preview before prediction."
        )
    if not any(points):
        meta["warnings"].append("No track. Select two consecutive manual anchors.")
    for key in ("bounce_results", "annotated_video", "edge_results", "virtual_hotspot"):
        try:
            if key == "bounce_results":
                dst = out / "bounce_results.json"
                dst.write_text(json.dumps(info, indent=2))
                result[key] = str(dst)
            elif key == "annotated_video":
                result[key] = render(path, out, points, hit, fps, w, h)
            elif key == "virtual_hotspot":
                if cfg.get("hotspot") is not None:
                    from .virtual_hotspot import export_manual

                    result[key] = export_manual(path, out, cfg["hotspot"], times)
            else:
                from .edge_detection import analyze

                result[key], result["audio_waveform"] = analyze(path, out, times, start)
        except Exception as exc:
            meta["warnings"].append(f"{key}: {exc}")
            warnings.warn(meta["warnings"][-1])
    dst = out / "metadata.json"
    dst.write_text(json.dumps(meta, indent=2))
    result["metadata_json"] = str(dst)
    return result
