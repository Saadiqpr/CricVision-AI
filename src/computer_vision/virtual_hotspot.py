"""An explicitly manual illustration, kept independent of impact detection."""

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def generate_virtual_hotspot(frame, x, y, sigma=12, intensity=1.0):
    h, w = frame.shape[:2]
    if not (
        0 <= x < w
        and 0 <= y < h
        and sigma > 0
        and np.isfinite(intensity)
        and 0 <= intensity <= 1
    ):
        raise ValueError("Invalid manual region")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    base = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.GaussianBlur(gray, (5, 5), 0))
    yy, xx = np.ogrid[:h, :w]
    spot = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    img = np.clip(base + (255 - base) * spot * intensity, 0, 255).astype("uint8")
    return cv2.putText(
        img,
        "Manual RGB simulation | Non-thermal",
        (5, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        min(0.65, w / 660),
        255,
        1,
        cv2.LINE_AA,
    )


def _tracked_contact_points(
    video_path: str | Path,
    frame_index: int,
    x: int,
    y: int,
    frame_count: int,
    width: int,
    height: int,
) -> list[tuple[float, float] | None]:
    positions: list[tuple[float, float] | None] = [None] * frame_count
    positions[frame_index] = (float(x), float(y))
    capture = cv2.VideoCapture(str(video_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, anchor = capture.read()
        if not success:
            raise ValueError(f"Could not decode selected contact frame {frame_index}.")
        previous_gray = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
        previous_point = np.array([[[x, y]]], dtype=np.float32)
        options = {"winSize": (21, 21), "maxLevel": 3}
        for index in range(frame_index + 1, frame_count):
            success, current = capture.read()
            if not success:
                break
            current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
            moved, status, _ = cv2.calcOpticalFlowPyrLK(
                previous_gray,
                current_gray,
                previous_point,
                None,
                **options,
            )
            if moved is None or status is None or not status[0, 0]:
                break
            returned, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
                current_gray,
                previous_gray,
                moved,
                None,
                **options,
            )
            point = moved[0, 0]
            if (
                returned is None
                or reverse_status is None
                or not reverse_status[0, 0]
                or np.linalg.norm(returned[0, 0] - previous_point[0, 0]) > 2.5
                or not (0 <= point[0] < width and 0 <= point[1] < height)
            ):
                break
            positions[index] = (float(point[0]), float(point[1]))
            previous_point = moved
            previous_gray = current_gray
    finally:
        capture.release()

    capture = cv2.VideoCapture(str(video_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, current = capture.read()
        if not success:
            raise ValueError(f"Could not decode selected contact frame {frame_index}.")
        current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        current_point = np.array([[[x, y]]], dtype=np.float32)
        options = {"winSize": (21, 21), "maxLevel": 3}
        for index in range(frame_index - 1, -1, -1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, previous = capture.read()
            if not success:
                break
            previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
            moved, status, _ = cv2.calcOpticalFlowPyrLK(
                current_gray,
                previous_gray,
                current_point,
                None,
                **options,
            )
            if moved is None or status is None or not status[0, 0]:
                break
            returned, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
                previous_gray,
                current_gray,
                moved,
                None,
                **options,
            )
            point = moved[0, 0]
            if (
                returned is None
                or reverse_status is None
                or not reverse_status[0, 0]
                or np.linalg.norm(returned[0, 0] - current_point[0, 0]) > 2.5
                or not (0 <= point[0] < width and 0 <= point[1] < height)
            ):
                break
            positions[index] = (float(point[0]), float(point[1]))
            current_point = moved
            current_gray = previous_gray
    finally:
        capture.release()
    return positions


def export_manual_replay(
    video_path: str | Path,
    output_dir: str | Path,
    region: dict[str, int],
    *,
    radius: int = 18,
    intensity: float = 0.8,
    fade_frames: int = 8,
    slow_motion_factor: float = 5.0,
) -> dict[str, str | int | float]:
    """Create a grayscale RGB-based contact illustration from a manual point."""
    source = Path(video_path)
    output = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Video does not exist: {source}")
    if (
        radius < 2
        or not 0.0 <= intensity <= 1.0
        or fade_frames < 0
        or not np.isfinite(slow_motion_factor)
        or not 1.0 <= slow_motion_factor <= 8.0
    ):
        raise ValueError(
            "Radius, intensity, fade duration, or slow-motion factor is invalid."
        )
    if not {"frame", "x", "y"} <= set(region):
        raise ValueError("Manual contact selection requires frame, x, and y.")
    frame_index, x, y = (region[key] for key in ("frame", "x", "y"))
    if any(type(value) is not int for value in (frame_index, x, y)):
        raise ValueError("Manual contact frame and coordinates must be integer pixels.")
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {source.name}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if (
            frame_count < 1
            or width < 2
            or height < 2
            or not np.isfinite(fps)
            or fps <= 0
        ):
            raise ValueError("Video metadata is incomplete.")
        if not 0 <= frame_index < frame_count or not 0 <= x < width or not 0 <= y < height:
            raise ValueError("Manual contact selection is outside the video.")
    finally:
        capture.release()

    positions = _tracked_contact_points(
        source,
        frame_index,
        x,
        y,
        frame_count,
        width,
        height,
    )
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "virtual_hotspot_raw.mp4"
    destination = output / "virtual_hotspot_replay.mp4"
    writer = cv2.VideoWriter(
        str(raw_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / slow_motion_factor,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not initialize the Virtual Hot Spot video writer.")
    capture = cv2.VideoCapture(str(source))
    try:
        for index in range(frame_count):
            success, frame = capture.read()
            if not success:
                raise ValueError(f"Could not decode video frame {index}.")
            point = positions[index]
            distance = abs(index - frame_index)
            if point is None or distance > fade_frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                fade = max(0.0, 1.0 - distance / (fade_frames + 1.0))
                gray = generate_virtual_hotspot(
                    frame,
                    int(round(point[0])),
                    int(round(point[1])),
                    sigma=radius,
                    intensity=float(intensity) * fade,
                )
            writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    finally:
        capture.release()
        writer.release()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raw_path.unlink(missing_ok=True)
        raise RuntimeError("FFmpeg is required to export browser-compatible MP4.")
    try:
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-i",
                str(raw_path),
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-movflags",
                "+faststart",
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raw_path.unlink(missing_ok=True)
        detail = getattr(error, "stderr", None) or str(error)
        raise RuntimeError(f"Could not encode Virtual Hot Spot MP4: {detail}") from error
    raw_path.unlink(missing_ok=True)
    manifest = {
        "video": str(destination),
        "frame": frame_index,
        "x": x,
        "y": y,
        "radius": radius,
        "intensity": float(intensity),
        "fade_frames": fade_frames,
        "slow_motion_factor": float(slow_motion_factor),
        "optical_flow_frames": sum(point is not None for point in positions),
        "simulation": True,
        "method": "Manual RGB point, optical flow where consistent, Gaussian fade",
        "thermal_camera_used": False,
        "contact_confirmed": False,
        "disclaimer": "Illustrative RGB simulation only; not thermal detection or proof of contact.",
    }
    manifest_path = output / "virtual_hotspot_results.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "video": str(destination),
        "results": str(manifest_path),
        "frame": frame_index,
        "timestamp_sec": frame_index / fps,
        "tracked_frames": manifest["optical_flow_frames"],
    }


def export_manual(path, out, region, times):
    """Render a labelled comparison for an explicitly selected RGB region."""
    import json
    from .preprocessing import frames

    index, x, y = (region[k] for k in ("frame", "x", "y"))
    if any(type(v) is not int for v in (index, x, y)) or not 0 <= index < len(times):
        raise ValueError("Use an integer frame index and original pixel coordinates")
    image = next(f for i, f in enumerate(frames(path)) if i == index)
    spot = generate_virtual_hotspot(image, x, y)
    combined = np.hstack([image, cv2.cvtColor(spot, cv2.COLOR_GRAY2BGR)])
    dest = out / "virtual_hotspot.png"
    if not cv2.imwrite(str(dest), combined):
        raise OSError("Failed to write virtual hotspot")
    details = dict(
        reference_frame=index,
        timestamp_sec=float(times[index]),
        estimated_region=dict(x=x, y=y),
        simulation=True,
        method="Manually selected RGB region",
        thermal_camera_used=False,
        contact_confirmed=False,
        edge_type="Undetermined",
        confidence=None,
    )
    (out / "hotspot_results.json").write_text(json.dumps(details, indent=2))
    return str(dest)
