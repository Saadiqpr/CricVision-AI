def estimate(points, height):
    """Image-plane turning point with two observations on either side."""
    for i in range(2, len(points) - 2):
        segment = points[i - 2 : i + 3]
        if any(p is None for p in segment):
            continue
        a, b, c, d, e = [p[1] for p in segment]
        if (
            c > 0.67 * height
            and a < b < c > d > e
            and min(c - a, c - e) > 0.04 * height
        ):
            return i
    return None
