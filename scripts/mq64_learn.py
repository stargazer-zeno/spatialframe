"""MQ64 paired nuisance prediction, residual calibration and first-only scheduling.

python -B scripts/mq64_learn.py ROOT
Writes model coefficients, single-view scores and ordered query lists. No oracle responses in policy.
"""
import argparse
from pathlib import Path
import numpy as np
from mq16_fit import require
from mq61_score import array
import mq64_data
from mq64_data import check, seal, KEYS, MODES, digest

METHODS = tuple("PRBAGDSYHZ")
HEADS = tuple("PRBAGDSY")
BUDGETS = (0, 23, 46, 92, 184)


def project(m, v):
    """Remove the full row space, including in rank deficient cases."""
    _, s, vt = np.linalg.svd(v, full_matrices=False)
    basis = vt[s > 1e-10*s.max()]
    return m-(m @ basis.T) @ basis


def ridge(x, y, weight=1.):
    return x.T @ np.linalg.solve(x @ x.T + np.eye(len(x))/weight, y)


def fit(x, d):
    x = x.astype(float)
    n = len(d)
    require(x.ndim == 3 and d.shape == x.shape[:2] == (n, 2) and n >= 2 and
            np.isfinite(x).all() and np.isfinite(d).all(), "paired inputs")
    mu = x.mean((0, 1))
    scale = np.sqrt(np.mean(((x-mu)**2).sum(2)))
    require(scale > 0, "constant states")
    z = (x-mu)/scale
    m, v = z.mean(1), (z[:, 0]-z[:, 1])/2
    b = d.mean(1)
    coef = np.stack([np.linalg.lstsq(np.column_stack((np.ones(n), r)), b, rcond=None)[0]
                     for r in d.T])
    centered = b-b.mean()
    a = project(m, v)
    sham = project(m, (z[:, 0]-np.roll(z[:, 1], 1, axis=0))/2)
    flat = z.reshape(2*n, -1)
    w = dict(P=ridge(a, centered), S=ridge(sham, centered), Y=ridge(a, np.roll(centered, 1)),
             G=ridge(flat, np.repeat(centered, 2), .5),
             D=ridge(flat, (d-b[:, None]).ravel(), .5))
    require(np.max(abs(v @ w["P"])) < 1e-8, "invariance")
    return dict(mu=mu, scale=scale, B=b.mean(), A=coef, **w)


def estimate(model, x, d, j):
    """Estimates signed action margins in the observed color code, before side mapping."""
    require(x.ndim == 2 and x.shape[0] == len(d) and d.shape == j.shape == (len(x),) and
            np.isin(j, [0, 1]).all() and np.isfinite(x).all() and np.isfinite(d).all(), "first view")
    z = (x-model["mu"])/model["scale"]
    scores = {k: d-model["B"]-z @ model[k] for k in ("P", "G", "S", "Y")}
    intercept, slope = model["A"][j].T
    scores.update(R=d, B=d-model["B"], A=d-intercept-slope*d, D=z @ model["D"])
    return scores


def calibrate(model, x, d):
    actual = d-d.mean(1, keepdims=True)
    e = {}
    for j in (0, 1):
        cand = estimate(model, x[:, j], d[:, j], np.full(len(d), j))
        for k, v in cand.items():
            e.setdefault(k, []).append(v-actual[:, j])
    return {k: np.stack(v) for k, v in e.items()}


def risk(score, bank):
    require(bank.shape[0] == len(score) and bank.ndim == 2 and bank.shape[1] > 0 and
            np.isfinite(bank).all() and np.isfinite(score).all(), "calibration")
    change = np.where(score[:, None] > 0, bank >= score[:, None], bank <= score[:, None])
    return np.where(abs(score) <= 1e-12, 1., change.mean(1))


def schedule(model, calibration, x, d, j, sha):
    require(len(sha) == len(set(sha)) == len(x), "photo keys")
    scores = estimate(model, x, d, j)
    scores.update(H=scores["P"], Z=scores["P"])
    results = {}
    for k in METHODS:
        s = scores[k]
        if k == "Z":
            order = np.random.default_rng(20261226).permutation(len(x))
        elif k in ("H", "R"):
            order = np.lexsort((sha, abs(s)))
        else:
            r = risk(s, calibration[k][j])
            order = np.lexsort((sha, abs(s), -r))
            if k == "P":
                results["risk"] = r
        results[k] = s*(1-2*j)
        results[k+"_rank"] = np.argsort(order)
    return results


def run(root):
    data = root/"data"
    check(data, mq64_data)
    out = root/"plan"
    out.mkdir()
    for key in KEYS:
        src = array(data/(key+"_source.npz"))
        train = src["block"] == 0
        model = fit(src["x"][train], src["d"][train])
        cal = calibrate(model, src["x"][~train], src["d"][~train])
        np.savez(out/(key+"_model.npz"), **model)
        np.savez(out/(key+"_cal.npz"), **cal)
        for mode in MODES:
            first = array(data/(key+"_"+mode+".npz"))
            decision = schedule(model, cal, **first)
            np.savez(out/(key+"_"+mode+".npz"), **decision)
            print(key, mode, "first", len(first["d"]), "online queries", sum(decision["risk"] >= .1))
    seal(out, __file__, data=digest(data/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
