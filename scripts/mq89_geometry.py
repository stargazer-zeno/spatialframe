"""Grid geometry shared by the MQ89 training replays.

Inputs are an old object polygon or proposal, two fixed hand rectangles,
and their original center fallback. Outputs are per-arm overlap counts.
"""
import numpy as np
from mq75_data import require, raster
from mq75_contact import rectangle

GRID = (270, 480)
HUMAN = ("B", "P", "R", "C", "V", "H")
AUTO = ("R", "C", "V", "S", "I", "U")


def parts(obj):
    """Take separate box unions. A polygon may collapse on the reduced grid."""
    out = np.zeros(GRID, np.uint8)
    n = 0
    for p in obj["segments"]:
        if len(p) < 3:
            continue
        n += 1
        xy = np.asarray(p, dtype=float)
        a, b = np.rint(np.maximum(xy.min(axis=0), 0)/4).astype(int)
        c, d = np.rint(np.minimum(xy.max(axis=0), [1920, 1080])/4).astype(int)
        if c >= a and d >= b:
            out[b:d+1, a:c+1] = 1
    require(n > 0, "no polygon")
    return n, out


def simple(mask):
    """Return full bounding rectangle, per-component rectangles and convex hulls."""
    import cv2
    require(mask.shape == GRID and mask.dtype == np.uint8, "target axes")
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    r, c, v = (np.zeros_like(mask) for _ in range(3))
    if num == 1:
        return 0, (r, c, v)
    x, y = stats[1:, :2].min(axis=0)
    w, h = (stats[1:, :2] + stats[1:, 2:4]).max(axis=0)
    r[y:h, x:w] = 1
    for k, (x, y, w, h, _) in enumerate(stats[1:], 1):
        c[y:y+h, x:x+w] = 1
        binary = (labels[y:y+h, x:x+w] == k).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(np.concatenate(contours))
        cv2.fillConvexPoly(v[y:y+h, x:x+w], hull, 1)
    v |= mask
    require((mask <= v).all() and (v <= c).all() and (c <= r).all(), "hull nesting")
    return num-1, (r, c, v)


def reference(obj):
    h = raster(obj)
    b = rectangle(obj)
    n, p = parts(obj)
    k, (r, c, v) = simple(h)
    require((p <= b).all() and (h <= p).all() and (r <= b).all()
            and (n > 1 or np.array_equal(p, b)), "annotation boxes")
    return n, k, (b, p, r, c, v, h)


def predicted(s, h):
    k, masks = simple(s)
    return k, (*masks, s, s & h, s | h)


def dilation():
    """Kernel of OpenCV DIST_L2 with the 3x3 mask at radius 3."""
    import cv2
    seed = np.ones((17, 17), np.uint8)
    seed[8, 8] = 0
    exact = (cv2.distanceTransform(seed, cv2.DIST_L2, 3) <= 3).astype(np.uint8)
    kernel = exact[5:12, 5:12].copy()
    require(kernel.sum() == exact.sum() == 29, "unexpected radius")
    return kernel


def measure(hands, masks, kernel):
    import cv2
    den = [cv2.countNonZero(m) for m in hands]
    require(len(den) == 2 and min(den) > 0, "empty or missing hand")
    rows = []
    for m in masks:
        region = cv2.dilate(m, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        counts = [cv2.countNonZero(cv2.bitwise_and(region, hand)) for hand in hands]
        rows.append([cv2.countNonZero(m), *counts])
    return dict(den=den, values=rows)


def decision(den, values, fallback):
    area, a, b = values
    delta = b / den[1] - a / den[0]
    if not area or abs(delta) <= 1e-10:
        return fallback
    return 1 if delta > 0 else -1
