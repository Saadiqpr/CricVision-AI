"""Short fixed-camera clips. Process at most 640 pixels wide."""

import cv2
import numpy as np
import subprocess
import json


def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def small(frame):
    h, w = frame.shape[:2]
    if w <= 640:
        return frame
    return cv2.resize(
        frame, (640, max(1, round(h * 640 / w))), interpolation=cv2.INTER_AREA
    )


def preprocess_frame(frame):
    blur = cv2.GaussianBlur(frame, (3, 3), 0)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    return blur, gray


def timing(path, n):
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Video has no usable playback rate")
    try:
        info = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(path),
            ]
        )
        pts = np.array(
            [float(x["best_effort_timestamp_time"]) for x in json.loads(info)["frames"]]
        )
        if len(pts) == n and np.isfinite(pts).all() and np.all(np.diff(pts) > 0):
            return fps, pts - pts[0], float(pts[0])
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        pass
    return fps, np.arange(n) / fps, None
