"""One observed hand, known person and object. Called by mq38_run.

fit_cut maximizes training hits only. Fit independently per held noun and
exclude every photo contributing to that evaluation group.
"""
import math
import numpy as np
from mq16_fit import require
from mq23_join import valid

RULES = ("keep", "edge", "center", "shift", "masked")
SINGLE = ("left", "right")


def geometry(point, box, obj):
    x, y = point
    px, py, pu, pv = box
    a, b, u, v = obj
    scale = math.hypot(pu-px, pv-py)
    require(px < pu and py < pv and a < u and b < v and
            all(map(math.isfinite, [*point, *box, *obj])), "bad geometry")
    def edge(cx, cy):
        return math.hypot(max(abs(x-cx)-(u-a)/2, 0), max(abs(y-cy)-(v-b)/2, 0))/scale
    ox, oy = (a+u)/2, (b+v)/2
    return dict(edge=edge(ox, oy), center=math.hypot(x-ox, y-oy)/scale,
                shift=edge((px+pu)/2, (py+pv)/2))


def sample(r, side):
    # Features only see this point. The other slot is deliberately unavailable.
    require(side in (0, 1) and r["side"] in (0, 1) and valid(r["box"], *r["size"])
            and valid(r["obj"], *r["size"]), "row")
    pos = r["hands"][side]
    return dict(photo=r["photo"], name=r["name"], person=r["person"], people=r["people"],
                slot=side, keep=int(side == r["side"]), other_flag=r["flags"][1-side],
                **geometry(pos, r["box"], r["obj"]))


def split(rows):
    single, masked = [], []
    for r in rows:
        if r["state"] in SINGLE:
            single.append(sample(r, SINGLE.index(r["state"])))
        elif r["state"] == "both":
            masked.extend(sample(r, side) for side in range(2))
    return single, masked


def fit_cut(x, y):
    """Maximize correct keep/reject classifications without splitting equal values."""
    require(x.shape == y.shape == (len(x),) and np.isfinite(x).all() and
            np.isin(y, [0, 1]).all(), "threshold input")
    if not len(x):
        return "always"
    values, inv = np.unique(x, return_inverse=True)
    gains = np.bincount(inv, weights=2*y.astype(int)-1)
    totals = np.r_[0., gains.cumsum()]
    best = np.flatnonzero(totals == totals.max())[-1]
    if best == len(values):
        return "always"
    if best == 0:
        return "never"
    lo, hi = values[best-1:best+1]
    middle = lo + (hi-lo)/2
    return float(lo if middle >= hi else middle)


def accept(distance, threshold):
    if threshold in ("always", "never"):
        return threshold == "always"
    require(math.isfinite(threshold) and math.isfinite(distance), "nonfinite")
    return distance <= threshold


def train(rows, noun, excluded, keys):
    selected = [r for r in rows if r["name"] != noun and r["photo"] not in excluded]
    labels = np.array([r["keep"] for r in selected], int)
    return dict(n=len(selected), positives=int(labels.sum()),
                cuts={k: fit_cut(np.array([r[k] for r in selected]), labels) for k in keys})


def crossfit(single, masked):
    folds = {}
    for noun in sorted({r["name"] for r in single}):
        photos = {r["photo"] for r in single if r["name"] == noun}
        real = train(single, noun, photos, ("edge", "center", "shift"))
        dual = train(masked, noun, photos, ("edge",))
        require(dual["n"] == dual["positives"]*2, "synthetic balance")
        folds[noun] = dict(test_photos=len(photos), single=real, masked=dual)
    predictions = []
    for r in single:
        f = folds[r["name"]]
        keep = {k: accept(r[k], cut) for k, cut in f["single"]["cuts"].items()}
        keep.update(keep=True, masked=accept(r["edge"], f["masked"]["cuts"]["edge"]))
        predictions.append({k: r["slot"] if keep[k] else 1-r["slot"] for k in RULES})
    return folds, predictions
