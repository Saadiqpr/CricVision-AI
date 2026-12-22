"""Explicit opt-in replay for the same video and its reviewed CSV."""

import csv, json
from pathlib import Path
from .pipeline import HEADER
from .preprocessing import frames


def use_reviewed_csv(video_path, csv_path, output_dir, delivery_id):
    out = Path(output_dir)
    csv_path = Path(csv_path)
    if out.resolve() == csv_path.resolve().parent:
        raise ValueError("Choose a new output directory to preserve the reference CSV.")
    with csv_path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != HEADER:
            raise ValueError("Unexpected CSV columns")
        rows = list(reader)
    if not rows or len(rows) != sum(1 for _ in frames(video_path)):
        raise ValueError("Frame count mismatch")
    anchors = {}
    hits = []
    for i, r in enumerate(rows):
        if (
            r["delivery_id"] != str(delivery_id)
            or int(r["frame"]) != i
            or r["visible"] not in ("0", "1")
        ):
            raise ValueError(f"Invalid delivery, frame or visibility at row {i}")
        if r["visible"] == "0" and (r["x"] or r["y"]):
            raise ValueError("Missing observations require empty coordinates")
        anchors[str(i)] = (
            [float(r["x"]), float(r["y"])] if r["visible"] == "1" else None
        )
        if r["bounce"] == "1":
            hits.append(i)
    if len(hits) > 1:
        raise ValueError("Multiple bounce annotations")
    out.mkdir(exist_ok=True, parents=True)
    (out / "tracking.json").write_text(
        json.dumps(dict(anchors=anchors, bounce_frame=next(iter(hits), None)))
    )
