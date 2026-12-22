"""Motion plus LAB red/pink or HSV yellow segmentation."""

import cv2
import numpy as np


def candidates(img, bg, color="auto"):
    _, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    move = cv2.absdiff(img, bg).max(axis=2) > 18
    red = (a > 141) & ((b < 150) | (a > 178))
    yellow = (hue >= 10) & (hue <= 40) & (sat > 80) & (val > 95)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    result = []
    for kind, mask in [("red", red), ("yellow", yellow)]:
        if color not in ("auto", kind):
            continue
        binary = cv2.morphologyEx(
            (mask & move).astype("uint8"), cv2.MORPH_CLOSE, kernel
        )
        for cnt in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            area = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            if not (3 <= area <= 1250 and max(w, h) <= 62 and 0.17 < w / h < 6):
                continue
            m = cv2.moments(cnt)
            p = np.array([m["m10"] / area, m["m01"] / area], dtype=np.float32)
            result.append((p, kind))
    return result
