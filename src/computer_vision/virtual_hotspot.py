"""An explicitly manual illustration, kept independent of impact detection."""

import cv2
import numpy as np


def generate_virtual_hotspot(frame, x, y, sigma=12):
    h, w = frame.shape[:2]
    if not (0 <= x < w and 0 <= y < h and sigma > 0):
        raise ValueError("Invalid manual region")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    base = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.GaussianBlur(gray, (5, 5), 0))
    yy, xx = np.ogrid[:h, :w]
    spot = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    img = np.clip(0.55 * base + 220 * spot, 0, 255).astype("uint8")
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
