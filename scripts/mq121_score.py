"""Score MQ121 against the 609 historical training answers after freezing.

python -B scripts/mq121_score.py MQ16 RUN PIN NEW_JSON
Reports joint outcomes, paired changes, clustered intervals and exact reassignments.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mq8_data import digest
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq101_audit import answers, paired, SEED, REPS, SIZES
from mq118_score import assignment
import mq121_decode as decoder

PRIMARY = ("V-L", "S-L", "Q-L", "P-L", "V-S", "V-P", "L-D", "V-D")
STEPS = ("A-L", "G-A", "K-G", "KV-K", "AV-V", "GV-AV", "KV-GV", "KV-V", "KV-D", "KV-L")
SENSITIVITY = ("VL-V", "VN-V", "VL-L", "VL-S")
same = np.testing.assert_array_equal


def frozen(run, pin):
    meta = seal(run/"blind", pin)
    require(meta["code"] == digest(Path(decoder.__file__)) and meta["protocol"] == digest(decoder.inputs.PLAN),
            "policy version")
    info = seal(run/"selected", meta["selected"])
    require(info["protocol"] == meta["protocol"], "protocol")
    d = array(run/"blind/decisions.npz")
    for key, data in array(run/"selected/routes.npz").items():
        same(d[key], data)
    return d


def scopes(d):
    part, single, new = d["part"], d["side"] != 0, d["recover"]
    return dict(all=np.ones(len(part), bool), **{p: part == p for p in SIZES},
                lower=part != "hand", original=d["h"] != 0, gap=d["h"] == 0,
                single=single, single_only=single & ~new, recovered=new, pair_only=new & ~single,
                overlap=single & new, neither=d["V"] == 0)


def summary(pred, y):
    hit = pred == y[:, None]
    return dict(correct=hit.sum(0).tolist(), unanswered=(pred == 0).sum(0).tolist(),
                failed=int((~hit).all(1).sum()), all_correct=int(hit.all(1).sum()),
                explicit_wrong=int(((~hit) & (pred != 0)).all(1).sum()))


def contrast(new, old, y, group, interval):
    result = paired(old, new, y, group if interval else None)
    result.update(changed=int(sum(new != old)), tie_rescued=int(sum((new == y) & (old == 0))),
                  tie_harm=int(sum((old == y) & (new == 0))))
    if interval:
        _, g, counts = np.unique(group, return_inverse=True, return_counts=True)
        net = np.bincount(g.reshape(-1), weights=(new == y).astype(int)-(old == y))
        result.update(group_pp=round(float(100*np.mean(net/counts)), 3), positive=int(sum(net > 0)),
                      negative=int(sum(net < 0)), min_drop=int(result["net"]-net.max()),
                      max_drop=int(result["net"]-net.min()))
    return result


def single_control(side, y, part):
    require(len(y) and (abs(side) == 1).all(), "one-sided controls")
    use = side == 1
    by = [(np.flatnonzero(part == p), int(use[part == p].sum())) for p in sorted(set(part))]
    result = assignment(y.astype(int), by, use)
    left = int(sum(y == -1))
    # Starting from all left, switching each row to right changes its hit by y.
    freq = {str(left+int(k)): v for k, v in result["counts"].items()}
    right = int(sum(y == 1))
    observed = int(sum(side == y))
    same(observed, result["actual"]+left)
    return dict(n=len(y), right_votes=int(sum(use)), observed=observed, left=left, right=right,
                opposite=len(y)-observed, mean=round(left+result["mean"], 6),
                tail_ge=result["tail_ge"], assignments=result["assignments"], counts=freq)


def panel(d, y, mask, name):
    group, yy = d["group"][mask], y[mask]
    interval = name in ("all", "hand", "foot", "leg", "lower")
    arms = decoder.ARMS if interval else decoder.ARMS[:6]
    pred = {k: d[k+"_vote"][mask] for k in arms}
    values = {k: summary(a, yy) for k, a in pred.items()}
    contrasts = {}
    for key in PRIMARY+(STEPS if interval else ()):
        new, old = key.split("-")
        contrasts[key] = {m: contrast(pred[new][:, j], pred[old][:, j], yy, group, interval)
                          for j, m in enumerate(decoder.ALL)}
    result = dict(n=len(yy), groups=len(set(group)), scores=values, paired=contrasts)
    if interval:
        for arm in decoder.EXTRA:
            pred[arm] = d[arm+"_vote"][mask, None]
        result["iv_extra"] = {k: summary(pred[k], yy) for k in decoder.EXTRA}
        result["iv_pairs"] = {}
        for key in SENSITIVITY:
            new, old = key.split("-")
            result["iv_pairs"][key] = contrast(pred[new][:, -1], pred[old][:, -1], yy, group, True)
        hit = {k: (v == yy[:, None]).any(1).astype(int) for k, v in pred.items() if k in arms}
        result["rescued_joint"] = {k: paired(hit[k.split("-")[1]], hit[k.split("-")[0]],
                                             np.ones(len(yy), int), group)
                                   for k in ("V-L", "S-L", "V-S", "KV-K", "KV-L")}
    return result


def main(source, run, pin, out):
    d = frozen(run, pin)
    y, photos = answers(source, d["ids"])
    require(set(d["sha"]) == photos and len(y) == len(photos) == 609, "answer set")
    sets = scopes(d)
    results = {k: panel(d, y, mask, k) for k, mask in sets.items()}
    control = {}
    for name in ("all", *SIZES):
        take = sets["single"] & sets[name]
        control[name] = single_control(d["side"][take], y[take], d["part"][take])
    for k in ("all", *SIZES):
        for m in decoder.ALL:
            a, b = (results[k]["paired"][name][m] for name in ("V-L", "KV-K"))
            require(a == b, "fallback effect depends on paired base")
        same(results[k]["rescued_joint"]["V-L"]["net"], results[k]["rescued_joint"]["KV-K"]["net"])
    same(results["all"]["scores"]["L"]["correct"], [430, 425, 408])
    same(results["lower"]["scores"]["KV"]["correct"], [268, 276, 266])
    data = dict(blind=pin, seed=SEED, bootstrap=REPS, evidence_verified=False,
                models=decoder.ALL, panels=results, single_control=control)
    with out.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print({k: v["correct"] for k, v in results["all"]["scores"].items()})
    print("primary", results["all"]["paired"]["V-L"])
    print(digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "source run pin out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
