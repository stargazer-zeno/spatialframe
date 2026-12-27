"""Shared per-query mask geometry for the MQ76 capture check and offline analysis.

Call describe with ordered candidate masks and original prompt boxes.
"""
import math

import numpy as np

from mq75_contact import decide
from mq75_data import features, require


def fill(mask):
    """Replace a binary proposal by its own tight filled rectangle on the same grid."""
    out = np.zeros_like(mask)
    y, x = np.nonzero(mask)
    if len(y):
        out[y.min():y.max()+1, x.min():x.max()+1] = True
    return out


def describe(masks, boxes):
    import cv2
    require(masks.shape == (3, 270, 480) and masks.dtype == bool, "mask axes")
    b = np.asarray(boxes, dtype=float)
    points = (b[:, :2] + b[:, 2:]) / 2
    missing = bool(not masks.any(axis=(1, 2)).all())
    dt = cv2.distanceTransform((~masks[2]).astype("uint8"), cv2.DIST_L2, 3)
    x = np.array([features(math.dist(points[2], points[j]), dt[masks[j]]) for j in range(2)])
    if missing:
        x[:, 2:] = 0.
    f, safe = decide(x[:, 3], x[:, 4] ** 2, x[:, 0])
    return x, int(f), int(safe), missing


def consistency(a, b, boxes):
    union = (a | b).sum(axis=(1, 2))
    changed = (a ^ b).sum(axis=(1, 2)) / np.maximum(1, union)
    require(changed.max() <= .001, "mask depends on neighboring prompt")
    require(describe(a, boxes)[1:] == describe(b, boxes)[1:], "contact changed")
    return float(changed.max())
