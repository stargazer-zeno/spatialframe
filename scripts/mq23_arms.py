"""Six-parameter arm identity probes for mq23_hands and mq23_transfer.

Pass pose joints and image dimensions to geometry. Fit sees only features and
order labels. Joint chain membership is privileged, even after anonymization.
"""
from hashlib import sha256
import math
import numpy as np

SEED = 20261226
METHODS = ("body_bal", "xy_bal", "body", "xy")


def fold(name):
    return int(sha256(f"{SEED}:{name}".encode()).hexdigest(), 16) % 4


def describe(chains, hip):
    """Two chains in *candidate* order. No anatomical names or side flags."""
    down = hip - chains[:, 0].mean(0)
    norm = np.linalg.norm(down)
    x, y = down / norm
    raw = (chains[1] - chains[0]) / norm
    return dict(xy=raw.ravel(), body=(raw @ np.array([[y, x], [-x, y]])).ravel())


def geometry(pts, w, h, proxy=None):
    """Halpe uses wrists. MQ8 uses its original two hand proxies in named order."""
    core = np.asarray(pts[5:13], dtype=float).reshape(4, 2, 3)
    xy = core[:, :, :2]
    score = core[:, :, 2]
    reliable = (score == 2) if proxy is None else (score >= .5)
    valid = (reliable & np.isfinite(core).all(2) & (xy >= 0).all(2)
             & (xy < [w, h]).all(2))
    hands = xy[2] if proxy is None else np.asarray(proxy)
    minimum = max(8., .035 * min(w, h))
    if ((proxy is None and not valid[2].all()) or hands[0, 0] == hands[1, 0]
            or math.dist(*hands) < minimum):
        return None, None, None
    left = int(hands[0, 0] > hands[1, 0])
    slots = [left, 1-left]
    points = hands[slots].tolist()
    if not valid.all() or np.linalg.norm((xy[3] - xy[0]).mean(0)) < minimum:
        return points, left, None
    return points, left, describe(xy[:3, slots].transpose(1, 0, 2), xy[3].mean(0))


def fit(rows):
    y = np.array([2*r["left"]-1 for r in rows])
    if set(y) != {-1, 1}:
        raise ValueError("missing order")
    b = {}
    for method in METHODS:
        x = np.stack([r["feat"][method.split("_")[0]] for r in rows])
        weights = np.full(len(rows), 1 / len(rows))
        if method.endswith("_bal"):
            for value in (-1, 1):
                weights[y == value] = .5 / (y == value).sum()
        b[method] = np.linalg.solve((x.T * weights) @ x + .01*np.eye(6),
                                    x.T @ (weights*y)).tolist()
    return b


def predict(feat, b):
    values = dict(screen=0, reverse_screen=1)
    for key in ("body", "xy"):
        values[key+"_shoulder"] = int(feat is None or feat[key][0] > 0)
    for method in METHODS:
        values[method] = int(feat is None or feat[method.split("_")[0]] @ b[method] > 0)
    return values


def crossfit(people):
    good = [r for r in people if r["feat"] is not None]
    stats = []
    for k in range(4):
        train = [r for r in good if r["fold"] != k]
        test = [r for r in good if r["fold"] == k]
        if not test or {r["photo"] for r in train} & {r["photo"] for r in test}:
            raise ValueError("invalid photo split")
        b = fit(train)
        stats.append(dict(held_out=len(test), train=len(train), coefficients=b))
        for r in test:
            r["pred"] = predict(r["feat"], b)
    return good, stats, fit(good)


def identity(rows):
    counts = [sum(r["left"] == y for r in rows) for y in (0, 1)]
    result = {}
    for key in rows[0]["pred"] if rows else []:
        hits = [sum(r["pred"][key] == r["left"] == y for r in rows) for y in (0, 1)]
        result[key] = dict(hits=hits, total=sum(hits),
                           balanced=sum(k/n for k, n in zip(hits, counts))/2 if min(counts) else None)
    return dict(n=len(rows), images=len({r["photo"] for r in rows}), order=counts,
                methods=result)
