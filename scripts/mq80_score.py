"""Measure MQ80 off-position controls and group-held-out linear probes.

python -B scripts/mq80_score.py MQ79 MQ72 FREEZE NEW
Only historical training answers enter this step. Save all predictions privately.
"""
import argparse
from pathlib import Path

import numpy as np
import mq80_depth as cues
from mq8_data import dump, digest
from mq61_score import array
from mq77_inputs import MODELS, seal
from mq77_policy import require, sign
from mq78_overlap import PRE
from mq79_score import pairs

FROZEN = "8c8dbd7eefac3a82380e5182c22c56dfbc7909c387fb0d08c7dff4d74827dd78"
REFERENCE = "82caf259567faae3aae2798c7b53d477cd95982929a5fcc77ef7a20cf2e69652"
SEED = 20261227
READOUTS = ("C", "row", "shift")


def contrast(x, b, y, groups, m, ci=True):
    require(((x[m] != 0) & (b[m] != 0) & (y[m] != 0)).all(), "missing on support")
    v = pairs(x, b, y, groups, m, ci)
    v.update(hits=int((x[m] == y[m]).sum()), baseline=int((b[m] == y[m]).sum()),
             disagree_groups=len(set(groups[m & (x != b)])))
    if v["groups"] > 1:
        _, g = np.unique(groups[m], return_inverse=True)
        diff = (x[m] == y[m]).astype(int) - (b[m] == y[m]).astype(int)
        v["min_without_group"] = int(diff.sum() - np.bincount(g, weights=diff).max())
    return v


def strata(d, m):
    keys = list(zip(d["part"][m], d["category"][m], d["low"][m], abs(d["disp"][m]) > .05))
    return [np.array([i for i, k in enumerate(keys) if k == value]) for value in sorted(set(keys))]


def shuffle(d, target, m, reps=10000):
    low, c = d["low"][m], d["C"][m]
    groups, y = d["group"][m], target[m]
    require((c*low != 0).all(), "shuffle support")
    flip = c != low
    rng = np.random.default_rng(SEED)
    draws = np.broadcast_to(flip, (reps, len(flip))).copy()
    blocks = strata(d, m)
    live = [k for k in blocks if np.unique(flip[k]).size > 1]
    for k in live:
        draws[:, k] = rng.permuted(draws[:, k], axis=1)
    moved = (draws != flip).sum(1)
    selected = np.concatenate(live) if live else np.array([], dtype=int)
    net = draws @ np.where(low == y, -1, 1)
    observed = int((c == y).sum() - (low == y).sum())
    return dict(seed=SEED, repeats=reps, strata=len(blocks), variable=len(live),
                exchangeable_rows=len(selected), groups=len(set(groups[selected])),
                changed_mean=float(moved.mean()), changed_max=int(moved.max()),
                observed=observed, mean=float(net.mean()), at_least=int((net >= observed).sum()),
                interval=np.quantile(net, [.025, .975]).tolist()), draws


def logo(x, y, g, fallback):
    """Hold out all examples in each connected group, with unit ridge penalty."""
    require(len(set(g)) > 1 and len(x) == len(y) == len(g) == len(fallback), "folds")
    out = np.zeros(len(y), dtype=int)
    weights = np.empty_like(x, dtype=float)
    for k in np.unique(g):
        test = g == k
        train = x[~test]
        coef = np.linalg.solve(train.T @ train + np.eye(x.shape[1]), train.T @ y[~test])
        z = sign(x[test] @ coef)
        out[test] = np.where(z, z, fallback[test])
        weights[test] = coef
    return out, weights


def probes(d, target, m):
    g = d["group"][m]
    if len(set(g)) < 2:
        return {}, {}
    fixed = [d[k][m] for k in ("low", "slope", "head", "span")]
    saved, pred = {}, {}
    for k in READOUTS:
        design = np.column_stack([*fixed, d[k][m]])
        p, w = logo(design, target[m], g, fixed[0])
        pred[k] = p
        saved[k+"_output"], saved[k+"_coef"] = p, w
    keep = np.ones(len(g), bool)
    return {k:contrast(pred["C"], pred[k], target[m], g, keep, False)
            for k in READOUTS[1:]}, saved


def decide(by_low, controls, probe):
    v = by_low["common"]
    gate = dict(support=v["disagree_groups"] >= 6, effect=v["net"] >= 3,
                interval=v.get("ci", [0])[0] > 0,
                rare=by_low["rare"]["net"] > 0, one=by_low["one"]["net"] > 0)
    for name in READOUTS[1:]:
        z = controls[name]
        gate[name] = (z["disagree_groups"] >= 6 and z["net"] > 0 and
                      z.get("min_without_group", 0) > 0)
        gate["probe_"+name] = bool(probe and probe[name]["net"] > 0)
    return dict(checks=gate, proceed=all(gate.values()))


def deployment(d, base, y, groups):
    ix = d["ix"]
    a = np.zeros(len(y), bool)
    a[ix] = d["mult"] != 0
    predictions, stats = {"M":base}, {}
    for k in cues.CUES:
        replace = d[k]*d["mult"]
        z = base.copy()
        z[ix] = np.where(replace, replace, base[ix])
        predictions[k] = z
        stats[k] = dict(request=contrast(z, base, y, groups, a),
                        full=contrast(z, base, y, groups, np.ones(len(y), bool)))
    return stats, predictions

def run(root, prior, freeze, out):
    sealdata = seal(freeze, FROZEN)
    require(sealdata["plan"] == digest(cues.PROTOCOL) == cues.PLAN
            and sealdata["code"] == digest(Path(cues.__file__)), "protocol")
    seal(prior/"predictions", PRE)
    ref = root/"scored/reference.npz"
    require(digest(ref) == REFERENCE, "reference")
    d, ref = array(freeze/"cues.npz"), array(ref)
    y, groups = ref["y"], ref["groups"]
    ix, g = d["ix"], d["group"]
    np.testing.assert_array_equal(groups[ix], g)
    require(len(y) == 609 and np.isin(y, [-1, 1]).all(), "binary targets")
    target = y[ix]*d["mult"]
    m = cues.masks(d)
    low = {k:contrast(d["C"], d["low"], target, g, mask)
           for k, mask in m.items() if k != "request"}
    controls = {k:contrast(d["C"], d[k], target, g, m["controls"]) for k in ("row", "shift")}
    extra = {k:contrast(d["C"], d[k], target, g, m[mask])
             for k, mask in [("head", "triple"), ("local", "residual")]}
    perm, draws = shuffle(d, target, m["common"])
    probe, stored = probes(d, target, m["controls"])
    out.mkdir()
    np.savez(out/"probes.npz", **stored, flips=draws, ix=ix[m["controls"]])
    result = dict(vs_low=low, controls=controls, extra=extra, shuffle=perm, probes=probe,
                  decision=decide(low, controls, probe), deployment={})
    for model in MODELS:
        base = array(prior/"predictions"/(model+".npz"))["M"]
        require(np.isin(base, [-1, 1]).all(), "base")
        stats, pred = deployment(d, base, y, groups)
        result["deployment"][model] = stats
        np.savez(out/(model+".npz"), **pred)
        print(model, {k:row["full"]["hits"] for k,row in stats.items()})
    for k, rows in [("low", low), ("controls", controls), ("extra", extra), ("readout", probe)]:
        print(k, {a:(v["n"],v["gain"],v["harm"],v["net"]) for a,v in rows.items()})
    print(low["common"], perm, result["decision"], sep="\n")
    dump(out/"scores.json", result)
    dump(out/"seal.json", dict(frozen=FROZEN, prior=PRE, targets=REFERENCE,
         code=digest(Path(__file__)), files={f.name:digest(f) for f in out.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prior", "freeze", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
