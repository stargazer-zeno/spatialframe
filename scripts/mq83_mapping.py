"""Identity-last dispatch and fixed identity interventions, independent of any dataset.

States -1/+1 are single reliable sides, 3 a usable pair, 0/2 require direct QA.
The decision API requests ONLY the necessary observations via callbacks.
"""
import math

import numpy as np
from mq77_policy import require, sign

MAPS = ("hand", "common", "reverse", "shoulder", "elbow", "wrist")


def dispatch(state, mapping, action, direct):
    """Return full decisions. Both callbacks receive row indices, not anatomical IDs.

    action(rows) returns two color-aligned margins per row, positive for screen-right.
    direct(rows) returns option-aligned signs for rows without a usable pair or side.
    mapping is ±1 on usable pairs only. Singletons cost no model query.
    """
    state, mapping = np.asarray(state), np.asarray(mapping)
    require(state.ndim == 1 and state.shape == mapping.shape and
            np.isin(state, [-1, 0, 1, 2, 3]).all(), "route")
    use = state == 3
    require(np.isin(mapping[use], [-1, 1]).all() and (mapping[~use] == 0).all(), "binding")
    result = state.astype(int)
    rows = np.flatnonzero(use)
    if rows.size:
        margins = np.asarray(action(rows), float)
        require(margins.shape == (len(rows), 2), "action order")
        result[rows] = sign(margins.mean(axis=1)) * mapping[rows]
    rows = np.flatnonzero(~use & (abs(state) != 1))
    if rows.size:
        answers = np.asarray(direct(rows))
        require(answers.shape == rows.shape and np.isin(answers, [-1, 0, 1]).all(), "direct")
        result[rows] = answers
    return result


def valid(point, size):
    x, y, score = point
    return 0 <= x < size[0] and 0 <= y < size[1] and score >= .5


def geometry(joints, size, points):
    """For one ordered pair. Unavailable controls return zero before fallback."""
    require(points[0][0] < points[1][0] and np.isfinite(points).all(), "point order")
    controls = {}
    for name, start in (("shoulder", 5), ("elbow", 7), ("wrist", 9)):
        left, right = joints[start:start+2]
        value = 0
        if valid(left, size) and valid(right, size):
            value = right[0] - left[0]
            if name == "elbow":
                def cost(i):
                    return math.dist(left[:2], points[i]) + math.dist(right[:2], points[1-i])
                value = cost(1) - cost(0)
        controls[name] = int(np.sign(value))
    return controls


def policies(state, hand, margins, direct, conf, shoulder, elbow, wrist):
    """Design matrix for replay only. Control predictions cannot affect dispatch."""
    pair = state == 3
    require(np.isfinite(conf).all() and margins.shape == (len(state), 2)
            and not margins[~pair].any(), "observations")
    maps = dict(hand=hand, common=-pair.astype(int), reverse=pair.astype(int))
    for name, ctrl in dict(shoulder=shoulder, elbow=elbow, wrist=wrist).items():
        require(np.isin(ctrl, [-1, 0, 1]).all() and not ctrl[~pair].any(), "control")
        maps[name] = np.where(pair & (ctrl == 0), -1, ctrl)
    result = {name: dispatch(state, m, lambda ix: margins[ix], lambda ix: direct[ix])
              for name, m in maps.items()}
    result["quality"] = np.where(pair, np.where(sign(conf) == 0, direct, sign(conf)), result["hand"])
    result["direct"] = direct
    return result
