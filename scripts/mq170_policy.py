"""MQ170 blind ranking rules for mq170_lock. Input accepted depth observations,
output fixed-size masks and tie counts. No outcomes, model calls or fitting.
"""
import hashlib
import numpy as np
from mq77_policy import require

SEED = 20261230
BUDGET = 10
QUOTAS = {"foot": 7, "leg": 3}
PRIMARY = ("margin", "shift")


def scale(maps):
    require(maps.ndim == 3 and len(maps) == 2 and np.isfinite(maps).all(), "map pair")
    lo, hi = np.percentile(maps, [5, 95], axis=(1, 2), method="linear")
    narrow = lo == hi
    spans = hi-lo
    if narrow.any():
        spans[narrow] = np.ptp(maps[narrow].astype(float), axis=(1, 2))
    require(np.isfinite(spans).all() and (spans > 0).all(), "flat depth")
    return spans, int(narrow.sum())


def risk_order(z):
    camera = z["camera"]
    sign = np.sign(camera[:, 0])
    require((np.abs(camera) > 1e-12).all() and (np.sign(camera[:, 1]) == sign).all(),
            "unaccepted depth")
    require(np.all(z["scale"] > 0) and np.all(z["count"] >= 0), "scale or shifts")
    margin = (np.abs(camera)/z["scale"]).min(1)
    shift = (sign[:, None]*z["shift_delta"]/z["scale"]).min(1)
    require(np.isfinite(margin).all() and np.isfinite(shift).all(), "finite evidence")
    return dict(margin=margin, shift=np.where(z["count"] > 0, shift, np.inf),
                raw=np.abs(camera).min(1))


def hashes(ids, domain):
    a = [hashlib.sha256(f"MQ170|{SEED}|{domain}|{s}".encode()).hexdigest() for s in ids]
    require(len(set(a)) == len(ids), "nonunique ranking keys")
    return np.array(a)


def pick(values, tie, part, quotas=None):
    selected = np.zeros(len(part), bool)
    ties = {}
    for k, n in (quotas or {"all": BUDGET}).items():
        mask = np.ones(len(part), bool) if k == "all" else part == k
        idx = np.flatnonzero(mask)
        require(len(idx) >= n > 0, "quota")
        rank = idx[np.lexsort((tie[idx], values[idx]))]
        selected[rank[:n]] = True
        eq = mask & (values == values[rank[n-1]])
        ties[k] = [int(eq.sum()), int((eq & selected).sum())]
    return selected, ties


def policies(z):
    a, b = z["old"], z["new"]
    require(len(a) == 64 and np.isin(a, [-1, 1]).all() and np.isin(b, [-1, 0, 1]).all(),
            "accepted votes")
    flags = {"joint": a != b}
    require(sum(a*b < 0) == sum(b == 0) == 5, "drift in joint disagreement")
    for k, n in QUOTAS.items():
        require(sum(flags["joint"] & (z["part"] == k)) == n, "part mismatch")
    tie = hashes(z["sha"], "tie")
    scores = dict(risk_order(z), random=hashes(z["sha"], "random"))
    ties = {}
    for name, v in scores.items():
        flags[name], ties[name] = pick(v, tie, z["part"])
        if name != "raw":
            alt = name+"_part"
            flags[alt], ties[alt] = pick(v, tie, z["part"], QUOTAS)
    require(all(x.sum() == BUDGET for x in flags.values()), "budget mismatch")
    return flags, ties
