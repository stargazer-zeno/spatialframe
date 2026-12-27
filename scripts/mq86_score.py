"""MQ86 analysis of frozen training decisions, no fitting.

python -B scripts/mq86_score.py MQ16 MQ58 MQ60 MQ61 MQ82 MQ83 BLIND OUT_JSON SEAL_SHA
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import MODELS, seal
from mq77_policy import require, sign
from mq83_check import KEYS
from mq83_score import BLIND, targets
from mq84_views import PANELS
from mq86_views import PLAN, PROTOCOL
import mq86_decode
import mq86_policy

SEED = 20261227
AGENTS = ("C", "G", "O", "M", "N", "R", "L", "direct")


def contrasts(pairs, group):
    """Paired, item-weighted, whole-cluster bootstrap, including common fallbacks."""
    keys, idx = np.unique(group, return_inverse=True)
    n = len(keys)
    require(n > 1, "singleton")
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
    denom = np.bincount(idx)[draws].sum(1)
    stats = {}
    for name, (a, b) in pairs.items():
        delta = np.asarray(a, float)-np.asarray(b, float)
        require(delta.shape == group.shape and np.isfinite(delta).all(), "paired outcomes")
        changes = np.bincount(idx, weights=delta)
        rates = 100*changes[draws].sum(1)/denom
        stats[name] = dict(gain=float(delta[delta > 0].sum()), harm=float(-delta[delta < 0].sum()),
                           net=float(delta.sum()), pp=float(100*delta.mean()),
                           ci=np.quantile(rates, [.025, .975]).tolist(),
                           omit_min=float(delta.sum()-max(changes)),
                           group_wins=int(sum(changes > 0)), group_losses=int(sum(changes < 0)))
    return stats


def independent(two, goal):
    """Each decision already uses the original screen coordinate system."""
    require(two.shape == (len(goal), 2) and np.isin(two, [-1, 0, 1]).all()
            and np.isin(goal, [-1, 1]).all(), "order labels")
    tie = (two == 0).any(1)
    return dict(both=(two == goal[:, None]).all(1), wrong=(two == -goal[:, None]).all(1),
                slot=(two[:, 0] != two[:, 1]) & ~tie, tie=tie)


def stages(data, mask, truth, group, intervals=True):
    outcome, details = {}, {}
    for arm in ("C", "G"):
        two = data[arm+"_separate"][mask]
        values = data[arm+"_raw"][mask]
        np.testing.assert_array_equal(two, sign(values.mean(2)))
        single = sign(values.reshape(len(two), 4))
        outcome[arm] = v = independent(two, truth)
        require(sum(int(sum(a)) for a in v.values()) == len(two), "partition")
        details[arm] = dict(**{k: int(sum(x)) for k, x in v.items()},
            order_hits=(two == truth[:, None]).sum(0).tolist(),
            four_right=int(sum((single == truth[:, None]).all(1))),
            four_wrong=int(sum((single == -truth[:, None]).all(1))),
            mean_abs=float(np.abs(values.mean(2)).mean()),
            avg_aligned=float((truth*values.mean((1, 2))).mean()))
    result = dict(n=len(truth), groups=len(set(group)), **details)
    if intervals:
        result["changes"] = contrasts({k: (outcome["C"][k], outcome["G"][k])
                                       for k in ("both", "wrong", "slot")}, group)
    return result


def support(data, meta, answers, ref=None):
    idx, h = data["rows"], data["h"]
    np.testing.assert_array_equal(idx, np.flatnonzero(meta["state"] == 3))
    np.testing.assert_array_equal(idx, np.flatnonzero(meta["hand"] != 0))
    np.testing.assert_array_equal(h, meta["hand"][idx])
    require(answers.shape == meta["hand"].shape and np.isin(answers, [-1, 1]).all(), "labels")
    group = meta["group"]
    proxy = answers[idx]*h
    indicators = dict(pairs=np.ones(len(h), bool))
    if ref is not None:
        np.testing.assert_array_equal(ref["noun"], group)
        np.testing.assert_array_equal(ref["y"], answers)
        available, strict = ref["ref"] != 0, ref["strict"].astype(bool)
        require(sum(available) == 114 and sum(strict) == 85 and not np.any(strict & ~available)
                and not np.any(available & (meta["hand"] == 0)), "matching reference")
        indicators.update(matched=available[idx], strict=strict[idx])
        np.testing.assert_array_equal(ref["ref"][available], meta["hand"][available])
        proxy = (ref["ref"]*answers)[idx]
    detail = {}
    for name, mask in indicators.items():
        truth = answers[idx]*h if name == "pairs" else proxy
        detail[name] = stages(data, mask, truth[mask], group[idx][mask])
    return detail


def evaluate(data, y, meta, ref=None):
    stages_by_group = support(data, meta, y, ref)
    idx, group = data["rows"], meta["group"]
    fixed = meta["hand"] == 0
    truth = y[idx]*data["h"]
    hits = {}
    for k in AGENTS:
        v = data[k]
        require(v.shape == y.shape and np.isin(v, [-1, 0, 1]).all(), "coverage")
        if k != "direct":
            np.testing.assert_array_equal(v[fixed], data["M"][fixed])
        hits[k] = (v == y).astype(float)
    hits["NR"] = (hits["N"]+hits["R"])/2
    for k in ("C", "G", "O"):
        z = data[k+"_raw"].reshape(len(idx), -1)
        np.testing.assert_array_equal(data[k][idx], data["h"]*sign(z.mean(1)))
    changes = contrasts({"C-"+k: (hits["C"], hits[k]) for k in ("G", "O", "M", "NR", "L")}, group)

    def cell(mask):
        return dict(n=int(sum(mask)), groups=len(set(group[mask])),
                    correct={k: float(v[mask].sum()) for k, v in hits.items()})

    cells = {k: cell(mask) for k, mask in dict(full=np.ones(len(y), bool), pairs=~fixed,
             fixed=fixed, rare=meta["hand"] == 1, usual=meta["hand"] == -1).items()}
    geom = {}
    for name in ("edge", "overlap", "other_wrist"):
        flag = data[name]
        for mask, label in ((flag, name), (~flag, "no_"+name)):
            if mask.any():
                whole = np.zeros(len(y), bool)
                whole[idx] = mask
                geom[label] = dict(deployed=cell(whole),
                    paired=stages(data, mask, truth[mask], group[idx][mask], False))
    raw = data["D_raw"]
    dup = sign(raw.mean(2))
    first = sign(raw*np.array([1, -1]))
    duplicate = dict(slots=int(dup.size), second=int(sum((dup == 1).ravel())),
        first=int(sum((dup == -1).ravel())), tie=int(sum((dup == 0).ravel())),
        mean_abs=float(np.abs(raw.mean(2)).mean()), blue=int((first == 1).sum()),
        red=int((first == -1).sum()), tied_color=int((first == 0).sum()), inputs=int(first.size))
    return dict(orders=stages_by_group, cells=cells, changes=changes, geometry=geom, duplicate=duplicate,
                averages={k: float(data[k].mean()) for k in
                          ("padding", "context", "overlap_fraction", "distance")},
                ties={k: int(sum(data[k] == 0)) for k in AGENTS},
                original_mean_abs=float(np.abs(data["O_raw"].mean(1)).mean()))


def gates(v, panel):
    primary = v["orders"]["matched" if panel == "transfer" else "pairs"]
    both = primary["changes"]["both"]
    flags = dict(more_both=both["net"] > 0, less_wrong=primary["C"]["wrong"] < primary["G"]["wrong"],
                 full=all(v["changes"]["C-"+k]["net"] >= 0 for k in ("G", "O", "M", "NR")))
    if panel == "transfer":
        flags.update(interval=both["ci"][0] > 0, robust=both["omit_min"] > 0,
                     strict=v["orders"]["strict"]["changes"]["both"]["net"] > 0)
    else:
        require(panel == "mirror", "panel")
    return flags


def run(base, mid, last, old, prev, archive, blind, out, prediction_sha):
    info = seal(blind, prediction_sha)
    require(info["plan"] == PLAN == digest(PROTOCOL) and info["decoder"] == digest(Path(mq86_decode.__file__))
            and info["policy"] == digest(Path(mq86_policy.__file__)), "prediction binding")
    seal(archive/"blind", BLIND)
    seal(prev/"data/keys", KEYS)
    gold = targets(base, mid, last, old, archive/"blind")
    reports = {}
    flags = {}
    for panel in PANELS:
        meta = array(archive/f"blind/{panel}.npz")
        reports[panel] = {}
        for key in MODELS:
            data = array(blind/f"{panel}_{key}.npz")
            ref = array(prev/f"data/keys/{key}_score.npz") if panel == "transfer" else None
            v = evaluate(data, gold[panel], meta, ref)
            reports[panel][key] = v
            flags[panel+"_"+key] = gates(v, panel)
            print(panel, key, v["cells"]["full"])
            print(v["orders"].get("matched", v["orders"]["pairs"]))
    passed = all(all(f.values()) for f in flags.values())
    dump(out, dict(plan=PLAN, predictions=prediction_sha, seed=SEED, panels=reports,
                   flags=flags, screening_passed=passed))
    print(out.resolve(), flags, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=8)
    parser.add_argument("pin")
    args = parser.parse_args()
    run(*args.paths, args.pin)
