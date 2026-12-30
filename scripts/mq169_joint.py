"""MQ169 interface for a future joint-pair audit, exercised by test_mq169.py.

Input is an original/flip depth-map pair and either pixel coordinates in official
pair order or a COCO133 pose in the same image. No reference or filename input.
Output is -1 for first nearer, +1 for second nearer, or 0 for abstention.
"""
import numpy as np
from mq31_chains import separate
from mq77_policy import require
from mq79_axis import distance, stable

COCO = {"ankle": (15, 16), "knee": (13, 14), "wrist": (9, 10)}


def ordered_pair(maps, points):
    """Map screen order into the two supplied slots. Points are zero-based pixels."""
    z = np.asarray(maps)
    require(z.ndim == 3 and z.shape[0] == 2 and min(z.shape[1:]) > 0 and
            np.isfinite(z).all(), "finite depth pair")
    _, h, w = z.shape
    require(len(points) == 2, "two slots")
    if any(pt is None for pt in points):
        return 0
    pts = np.asarray(points, float)
    require(pts.shape == (2, 2) and np.isfinite(pts).all(), "finite points")
    if np.any((pts < 0) | (pts >= [w, h])):
        return 0
    a, b = map(tuple, pts)
    if not separate((a, b), (w, h)):
        return 0
    first_on_left = a[0] < b[0]
    screen = (a, b) if first_on_left else (b, a)
    vote = int(stable(*distance(z, screen)))
    return vote if first_on_left else -vote


def auto_pair(maps, pose, joint, first_side):
    """For confirmed anatomical names only. Never borrow positions from the other arm."""
    require(joint in COCO and first_side in ("left", "right"), "target joint")
    xy = np.asarray(pose, float)
    require(xy.shape == (133, 3), "COCO133 pose")
    ids = COCO[joint]
    if first_side == "right":
        ids = ids[::-1]
    subset = xy[list(ids)]
    require(np.isfinite(subset).all(), "nonfinite joint")
    return ordered_pair(maps, [tuple(p[:2]) if p[2] >= .5 else None for p in subset])
