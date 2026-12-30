"""Post-lock wrist reference join for MQ163. Called only by mq163_score.

Check original training photos, wrist permutations and proxy sides, then
decompose decisions that actually select a candidate wrist.
"""
import numpy as np

from mq8_data import digest
from mq58_score import match
from mq61_score import array
from mq77_inputs import load, seal, TRAIN, MODELS
from mq77_policy import require
from mq90_inputs import PANEL, CPOSE
from mq150_data import run, same
from mq161_score import OUTCOMES, factors


def reference(root, name, z, y):
    ref = np.zeros(len(y), int)
    located = np.zeros(len(y), bool)
    if name == "crossed":
        r = run(root, "87_crossed")
        seal(r/"panel", PANEL)
        seal(r/"pose", CPOSE)
        truth = load(r/"panel/answers.json")
        roles, jobs = [load(r/"pose"/f) for f in ("map.json", "jobs.json")]
        same(z["sha"], [t["sha"] for t in truth])
        same(z["group"], [t["noun"] for t in truth])
        same(y, [2*t["y"]-1 for t in truth])
        for i, (v, t) in enumerate(zip(roles, truth, strict=True)):
            require(not t["evidence_verified"] and jobs[v["direct"]]["sha"] == t["sha"],
                    "crossed provenance")
            dual = v["count"] == 2 and v["action"] is not None
            require(dual == (z["h"][i] != 0), "crossed candidates")
            if dual:
                a, left = v["action"]
                require(jobs[a]["sha"] == t["sha"] and 1-2*left == z["h"][i], "wrist order")
                swap, located[i] = match(jobs[a]["points"], t["wrists"])
                if swap >= 0:
                    ref[i] = 1-2*swap
    else:
        p = run(root, "61_route")/"input/train.npz"
        require(digest(p) == TRAIN, "reference archive")
        a = array(p)
        block = {"source": 0, "transfer": 1}[name]
        take = a["block"] == block
        idx = a["row"][take]
        require(len(set(idx)) == len(idx) and idx.min() >= 0 and idx.max() < len(y), "rows")
        for key, val in (("sha", z["sha"]), ("h", z["h"]), ("y", y)):
            same(a[key][take], val[idx])
        ref[idx], located[idx] = a["ref"][take], a["located"][take]
        earlier = run(root, "77_repair")/"data"
        require(seal(earlier, OUTCOMES)["source"] == TRAIN, "reference version")
        for j, m in enumerate(MODELS):
            d = array(earlier/f"{m}_{block}_out.npz")
            for k in ("sha", "ref", "y", "located", "noun"):
                same(d[k], a[k][take])
            same(z["X"][idx, j], d["answers"][:, 0])
    same([int((ref != 0).sum()), int(located.sum())],
         dict(source=[84, 79], transfer=[114, 111], crossed=[56, 55])[name])
    require(np.all(~located | (ref != 0)) and np.all((ref == 0) | (abs(z["h"]) == 1)),
            "references without pair")
    return ref, located


def decompose(z, y, ref, located):
    """D has no observable wrist action, even if a wrist order is known."""
    h = z["h"]
    result = dict(dual=int(sum(h != 0)), no_reference=int(sum((h != 0) & (ref == 0))),
                  matched=int(sum(ref != 0)), close=int(sum(located)), models={})
    for j, m in enumerate(MODELS):
        pool = z["P"][:, j] != z["C"][:, j]
        masks = dict(matched=ref != 0, close=located, uncertain=(ref != 0) & ~located,
                     pool=(ref != 0) & pool)
        result["models"][m] = {
            k: {u: factors(z[k][ix, j]*h[ix], h[ix], ref[ix], y[ix]) for u, ix in masks.items()}
            for k in ("P", "X", "C", "U", "B", "mean")}
    return result
