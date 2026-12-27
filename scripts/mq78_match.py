"""Pair supplied and automatic wrist placements for mq78_score.

Uses sealed training references only after prediction. Positive final sign means
anatomical right. A sign of zero never counts as correct.
"""
from math import dist
import numpy as np
from mq58_score import match
from mq77_policy import require, sign


def ring(points, size):
    r = min(.40*dist(*points), max(5, .04*min(size)))
    return r, max(2, int(.36*r)), max(1, int(.28*r))


def geometry(points, given, size, h):
    require(h in (-1, 1) and dist(*given) > 0, "reference assignment")
    swap, close = match(points, given)
    if swap == -1:
        return None
    delta = max(dist(p, given[j ^ swap]) for j, p in enumerate(points))/dist(*given)
    require((delta < .5) == close, "radius test")
    return dict(error=delta, mapped=h*(1-2*swap), swap=swap, style=ring(points, size))


def paired(views, jobs, old, newer, d):
    n = len(views)
    y, candidate, ref = [np.array([2*r[k]-1 for r in old]) for k in ("side", "target", "left")]
    require(np.array_equal(candidate*(-ref), y), "shared reference")
    near, g, base_action = np.zeros((3, n), int)
    compatible, equal, same, order, valid = np.zeros((5, n), bool)
    errors = np.full((n, 2), -1.)
    for i, (v, truth, score) in enumerate(zip(views, old, newer, strict=True)):
        require(truth["i"] == i and truth["side"] == score["truth"] and
                v["name"] == truth["noun"] == score["noun"], "paired question")
        records = []
        for t, (name, h) in enumerate((("R", d["h"][i]), ("F", d["g"][i]))):
            p, j = score[name], d["index"][t, i]
            require((j >= 0) == bool(h) == p["available"], "arm availability")
            if j < 0:
                records.append(None)
                continue
            job = jobs[j]
            require(job["i"] == i and job["sha"] == v["sha"], "job pairing")
            rec = geometry(job["points"], v["points"], v["size"], h)
            records.append(rec)
            if rec:
                errors[i, t] = rec["error"]
                require(p["swap"] == rec["swap"] and p["located"] == (rec["error"] < .5)
                        and p["identity_ok"] == (rec["mapped"] == -ref[i]), "saved matching")
        r, f = records
        if not r:
            continue
        require(r["mapped"] == 1-2*truth["pose"], "pose assignment under replacement")
        valid[i] = True
        order[i] = not r["swap"]
        same[i] = r["style"] == ring(v["points"], v["size"])
        base_action[i] = d["B"][i]*r["mapped"]
        g[i] = 0 if truth["action"] == -1 else 2*truth["action"]-1
        if f and r["mapped"] == f["mapped"] and d["changed"][i]:
            compatible[i] = True
            equal[i] = r["style"] == f["style"]
            near[i] = np.sign(r["error"]-f["error"])
    identity = np.array([1-2*r["pose"] for r in old])
    supplied = np.where(valid, g*identity, d["B"])
    require(np.all(np.isin(identity[valid], [-1, 1])), "pose sign")
    output = dict(y=y, group=np.array([r["noun"] for r in old]), valid=valid, errors=errors,
                  same=same, order=order, compatible=compatible, equal=equal, near=near,
                  identity=identity == -ref, given=supplied, target=candidate, act=base_action,
                  gact=g, closer=np.where(near > 0, d["V"], d["B"]),
                  farther=np.where(near > 0, d["B"], d["V"]))
    for name, field in (("R", "a"), ("F", "b")):
        vote = sign(d[field].mean(1)) * d["h" if name == "R" else "g"]
        raw = [r[name]["answer"] for r in newer]
        vote = np.where(d["h" if name == "R" else "g"] != 0, vote, sign(d["direct"].mean(1)))
        require(np.array_equal(vote, [0 if t == -1 else 2*t-1 for t in raw]), "historical vote")
    return output
