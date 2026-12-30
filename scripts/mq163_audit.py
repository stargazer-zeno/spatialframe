"""Independently recount MQ163 decisions and audit directional support after scoring.

python -B scripts/mq163_audit.py RUNS BLIND PIN SUMMARY NEW_JSON
Training archives only. Produces aggregate opportunity and direction tables.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS
from mq150_data import run, HICO, LOCKED, same, SIZES
from mq163_lock import frozen, PRIOR
from mq163_policy import METHODS, MAIN, CONTROLS


def box_hit(a, b):
    if a is None:
        return False
    x, y = np.asarray(a), np.asarray(b)
    overlap = (np.minimum(x[2:], y[2:])-np.maximum(x[:2], y[:2])).clip(min=0).prod()
    union = (x[2:]-x[:2]).prod()+(y[2:]-y[:2]).prod()-overlap
    return union > 0 and 2*overlap >= union


def verify(z, old, j, base):
    p, x = old["A"][:, j], old["X"][:, j]
    d, a = z["raw"][:, j], z["marked"][:, j]
    gate = z["active"] & (a*p[:, None] < -1e-12).all(1)
    c = np.where(gate, -p, p)
    same(c, old["C"][:, j])
    for k, v in (("P", p), ("X", x), ("C", c), ("D", old["D"][:, j])):
        same(z[k][:, j], v)
    bias = z["bias"][:, j]
    signal, shift = (d[:, 0]+d[:, 1])/2, (d[:, 0]-d[:, 1])/2
    agree = dict(first=d[:, 0]*p, second=d[:, 1]*p, mean=signal*p,
                 U=signal*p-abs(shift), B=signal*p-abs(shift-bias))
    ix = np.flatnonzero(gate)
    for key, score in agree.items():
        same(z[key][:, j], np.where(gate & (score > 1e-12), p, c))
    for i, key in enumerate(MAIN):
        number = int((z[key][:, j] != c).sum())
        rand = np.random.default_rng([20261230, base+j, i]).random(len(c))
        for rule, val in (("random", rand), ("weak", abs(a.sum(1))), ("strong", -signal*p)):
            rows = sorted(ix, key=lambda q: (val[q], q))[:number]
            y = c.copy()
            y[rows] = p[rows]
            same(y, z[key+"_"+rule][:, j])
    return gate


def support(z, j, y, obj, pool):
    p, c = z["P"][:, j], z["C"][:, j]
    result = {}
    for name, ix in (("all", np.ones(len(p), bool)), ("pool", pool),
                     ("p_left", pool & (p < 0)), ("p_right", pool & (p > 0))):
        result[name] = dict(n=int(sum(ix)), truth_right=int(sum(ix & (y > 0))),
            box=int(sum(obj & ix)), right={k: int(sum(ix & (z[k][:, j] > 0)))
                                          for k in ("P", "D", "X", "C", "U", "B")},
            joint={k: int(sum(ix & obj & (z[k][:, j] == y))) for k in ("P", "C", "U", "B")})
    result["duplicates"] = {k: {other: int(sum(z[k][:, j] != z[other][:, j]))
                                for other in ("mean", "C", "P", k+"_strong", k+"_weak")}
                            for k in MAIN}
    result["fixed_box"] = dict(miss=int(sum(~obj)), side_error_on_hit=int(sum(obj & (p != y))),
        reachable=int(sum(obj & (c == y) & (p != y))), outside=int(sum(~pool & obj & (p != y))))
    return result


def audit(root, folder, pin, summary, out):
    info = frozen(folder, pin)
    scored = load(summary)
    require(scored["pin"] == pin, "summary pin")
    old = run(root, "150_trust")/"fitted"
    seal(old, PRIOR)
    earlier = run(root, "90_grounding")
    seal(earlier/"locked", LOCKED)
    source = run(root, "128_hico")
    seal(source/"selected", seal(source/"blind", HICO)["selected"])
    records = list(zip(load(earlier/"locked/evidence.json"),
                       load(earlier/"corrected/labels.json", LABELS),
                       load(source/"selected/routes.json"), strict=True))
    panels, start, count = {}, 0, 0
    for i, (name, (n, _)) in enumerate(SIZES.items()):
        z = array(folder/(name+".npz"))
        a = array(old/(name+".npz"))
        data = records[start:start+n]
        start += n
        same(z["sha"], [r["sha"] for r, _, _ in data])
        same(z["sha"], [v["sha"] for _, _, v in data])
        obj = np.array([box_hit(v["boxes"]["P"], r["obj"]) for r, _, v in data])
        y = np.array([t["y"] for _, t, _ in data])
        panels[name] = {}
        for j, m in enumerate(MODELS):
            pool = verify(z, a, j, 2*i)
            require(sum(pool) == info["panels"][name]["models"][m]["pool"], "conflicts")
            panels[name][m] = support(z, j, y, obj, pool)
            print(name, m, "P left/right", sum(pool & (a["A"][:, j] < 0)),
                  sum(pool & (a["A"][:, j] > 0)), panels[name][m]["fixed_box"])
        for sub, use in (("all", np.ones(n, bool)), ("clean", z["clean"])):
            entry = scored["panels"][name][sub]
            same([sum(use), sum(use & obj)], [entry["n"], entry["box"]])
            for metric, valid in (("side", use), ("joint", use & obj)):
                r = entry[metric]
                ok = {k: (z[k] == y[:, None]) & valid[:, None] for k in METHODS}
                for k, h in ok.items():
                    same(sum(use & ~h.any(1)), r["common_miss"][k])
                    for j, m in enumerate(MODELS):
                        row = r[m]["methods"][k]
                        same(sum(h[:, j]), row["correct"])
                        for ref in ("P", "C"):
                            u = row["vs_"+ref]
                            delta = h[:, j].astype(int)-ok[ref][:, j]
                            same([sum(delta > 0), sum(delta < 0), sum(delta)],
                                 [u["fixed"], u["harmed"], u["net"]])
                        if sub == "all" and k in MAIN:
                            stats = row["random"]
                            mu = sum(float(key)*v for key, v in stats["distribution"].items())
                            np.testing.assert_allclose(mu, stats["net"], atol=1e-12)
                            for tag in CONTROLS:
                                same(sum(h[:, j] != ok[k+"_"+tag][:, j]),
                                     sum(row["versus"][k+"_"+tag][f] for f in ("fixed", "harmed")))
                        count += 1
    require(start == len(records) and count == 360, "complete audit")
    dump(out, dict(pin=pin, summary=digest(summary), audit=digest(Path(__file__)),
                   post_score=True, panels=panels, counts=count))
    print("verified 90 decision vectors and", count, "metric counts")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "pin", "summary", "out"):
        cli.add_argument(k, type=str if k == "pin" else Path)
    audit(**vars(cli.parse_args()))
