"""Answer-pool accounting for mq37_run. Oracle counts are descriptive only."""
import numpy as np

from mq16_fit import require
from mq35_measure import compare
from mq36_stats import draws

MAIN = ("H", "BBh", "M", "color")
DIRECT = ("low", "high", "word")
STRATA = ("all", "common", "rare", "fallback", "missing", "one", "close", "left", "right")


def strata(h, state):
    """State uses -1/+1 for a single anatomical candidate, 0 missing, 2 close, 3 paired."""
    require(h.ndim == 1 and h.shape == state.shape and np.isin(h, [-1, 0, 1]).all()
            and np.isin(state, [-1, 0, 1, 2, 3]).all()
            and np.array_equal(state == 3, h != 0), "invalid pose groups")
    return dict(all=np.ones(len(h), bool), common=h == -1, rare=h == 1, fallback=h == 0,
                missing=state == 0, one=abs(state) == 1, close=state == 2,
                left=state == -1, right=state == 1)


def policy(m, state):
    require(m.shape == (len(state), 4), "M layout")
    return np.where((abs(state) == 1)[:, None], state[:, None], m)


def gains(a, b):
    return dict(hit=int(a.sum()), saved=int((a & ~b).sum()), lost=int((~a & b).sum()))


def analysis(d, y, groups):
    n = len(y)
    require(groups.shape == y.shape == d["h"].shape == (n,) and np.isin(y, [-1, 1]).all(),
            "population")
    masks = strata(d["h"], d["state"])
    require(all(d[k].shape == (n, 4) and np.isin(d[k], [-1, 1]).all() for k in MAIN)
            and all(d[k].shape == (n,) and np.isin(d[k], [-1, 0, 1]).all() for k in DIRECT),
            "invalid or missing response")
    require(all(np.array_equal(d[k][masks["fallback"]], d["H"][masks["fallback"]]) for k in MAIN)
            and np.array_equal(d["single"], policy(d["M"], d["state"])), "policy drift")
    for key in ("H", "BBh"):
        require((d[key] == d[key][:, :1]).all(), "nonconstant dual policy")
    hits = {k: d[k] == y[:, None] for k in (*MAIN, "single")}
    m, a, b, c = (hits[k] for k in ("M", "H", "BBh", "color"))
    available = a | b | m | c
    joint = ~available.any(1)
    extras = {k: d[k] == y for k in DIRECT}
    expanded = available.any(1) | np.logical_or.reduce(list(extras.values()))
    error = ~m
    ways = dict(H=error & a & ~b, BBh=error & ~a & b, both=error & a & b,
                neither=error & ~a & ~b)
    require(np.array_equal(sum(v.astype(int) for v in ways.values()), error.astype(int)), "partition")
    stats = {}
    for name, mask in masks.items():
        def count(v):
            return int(v[mask].sum())
        si = hits["single"][mask]
        before = m[mask]
        uncertain = mask & joint
        row = dict(n=count(mask), gold_right=count(y == 1), errors=count(error),
                   M_hits=count(m), M_all=count(m.all(1)), M_always_wrong=count(~m.any(1)),
                   partition={k: count(v) for k, v in ways.items()},
                   color_only=count(ways["neither"] & c), missing_cells=count(~available),
                   joint=count(joint), expanded_joint=count(~expanded),
                   original_rescues={k: int(v[uncertain].sum()) for k, v in extras.items()},
                   direct={k: dict(**gains(v[mask], a[mask, 0]), unanswered=count(d[k] == 0))
                           for k, v in extras.items()},
                   single=dict(hits=int(si.sum()), all=int(si.all(1).sum()),
                               saved=int((si & ~before).sum()), lost=int((~si & before).sum()),
                               joint_rescue=count(joint & hits["single"].all(1))))
        require(row["missing_cells"] == row["partition"]["neither"]-row["color_only"],
                "cell partition")
        if name in ("all", "fallback", "one") and mask.any():
            g, w = draws(groups[mask])
            row["difference"] = compare(si, before, w, g)
            row["groups"] = int(w.shape[1])
        stats[name] = row
    passed = (all(stats["all"]["difference"][t]["ci"][0] > 0 for t in ("mean", "all")) and
              all(stats[k]["single"]["hits"] > stats[k]["M_hits"] for k in ("left", "right")))
    return dict(stats=stats, validate_single=bool(passed)), dict(joint=joint,
                expanded=~expanded, missing=~available, single=hits["single"].all(1))


def overlap(masks, failures):
    x, y = failures["q4"], failures["q8"]
    out = {}
    for k, mask in masks.items():
        def count(v):
            return int(v[mask].sum())
        common = x["joint"] & y["joint"]
        require(np.array_equal(common, (x["missing"] & y["missing"]).all(1)), "models")
        out[k] = dict(n=count(mask), intersection=count(common), union=count(x["joint"] | y["joint"]),
                      q4_only=count(x["joint"] & ~y["joint"]), q8_only=count(y["joint"] & ~x["joint"]),
                      same_cell_missing=count(x["missing"] & y["missing"]),
                      expanded_intersection=count(x["expanded"] & y["expanded"]),
                      single_rescue=count(common & x["single"] & y["single"]))
    return out
