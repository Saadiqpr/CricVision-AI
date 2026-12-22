"""Forward-only association. Forecasts never become output coordinates."""

import cv2
import numpy as np

norm = np.linalg.norm


def verified_flow(prev, gray, point, forecast):
    opts = dict(winSize=(25, 25), maxLevel=3)
    start = point.reshape(1, 1, 2).copy()
    end, ok, _ = cv2.calcOpticalFlowPyrLK(
        prev,
        gray,
        start,
        forecast.reshape(1, 1, 2).copy(),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        **opts
    )
    if end is None or not ok.item():
        return None
    back, ok, _ = cv2.calcOpticalFlowPyrLK(gray, prev, end, None, **opts)
    if (
        back is not None
        and ok.item()
        and norm(back - start) < 2
        and norm(end - forecast) < 25
    ):
        return end.ravel()
    return None


def initial_pair(history):
    # Two moving points followed by a consistent third one suppress static clutter.
    best = None
    for i in range(len(history) - 2):
        for p, c in history[i]:
            for q, d in history[i + 1]:
                v = q - p
                if c != d or not 7 <= norm(v) <= 115:
                    continue
                for r, e in history[i + 2]:
                    err = norm(r - q - v)
                    if e != c or err > max(9, 0.65 * norm(v)) or v @ (r - q) <= 0:
                        continue
                    score = norm(r - p) - 1.4 * err
                    if best is None or score > best[0]:
                        best = (score, i, p, q, c)
        if best and best[0] > 28:
            break
    return best


def track(history, grays, manual):
    n = len(history)
    xy, source = [None] * n, ["missing"] * n
    seeds = dict(manual)
    kind = None
    if not any(p is not None for p in seeds.values()):
        pair = initial_pair(history)
        if pair is None:
            return xy, source
        _, i, p, q, kind = pair
        seeds.update({i: p, i + 1: q})
    k = cv2.KalmanFilter(4, 2)
    k.transitionMatrix = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
    )
    k.measurementMatrix = np.eye(2, 4, dtype=np.float32)
    k.processNoiseCov = np.diag([12, 12, 50, 50]).astype("float32")
    k.measurementNoiseCov = np.eye(2, dtype=np.float32) * 9
    last = None
    for i, options in enumerate(history):
        if i in manual and manual[i] is None:
            if last is not None:
                k.predict()
            continue
        if i in seeds:
            point = seeds[i]
            velocity = point - xy[i - 1] if i and xy[i - 1] is not None else np.zeros(2)
            k.statePost = np.r_[point, velocity].astype("float32").reshape(4, 1)
            k.errorCovPost = np.eye(4, dtype=np.float32) * 20
            source[i] = "manual" if i in manual else "detection"
            if i in manual:
                close = [
                    (norm(p - point), c) for p, c in options if norm(p - point) < 12
                ]
                kind = min(close)[1] if close else None
        else:
            if last is None or i - last > 3:
                continue
            state = k.predict().ravel()
            pred = state[:2]
            flow = None
            if i - last == 1:
                flow = verified_flow(grays[last], grays[i], xy[last], pred)
            targets = [pred]
            if xy[last][1] > 0.72 * grays[i].shape[0] and state[3] > 0:
                targets.append(
                    np.array([pred[0], xy[last][1] - 0.7 * (i - last) * state[3]])
                )
            ranked = []
            for p, c in options:
                if kind and c != kind:
                    continue
                dist = min(norm(p - t) for t in targets)
                if dist > 28 + 7 * (i - last - 1):
                    continue
                if norm(p - xy[last]) < 2:
                    continue
                support = flow is not None and norm(flow - p) < 7
                ranked.append((dist - (8 if support else 0), p, c, support))
            if not ranked:
                continue
            ranked.sort(key=lambda v: v[0])
            if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 2:
                continue
            _, point, kind, support = ranked[0]
            source[i] = "detection+LK" if support else "detection"
            k.correct(point.reshape(2, 1))
            # Restart vertical velocity when an observed reversal follows a descent.
            if len(targets) > 1 and point[1] < xy[last][1] - 3:
                velocity = (point - xy[last]) / (i - last)
                k.statePost = np.r_[point, velocity].astype("float32").reshape(4, 1)
        xy[i] = point
        last = i
    return xy, source
