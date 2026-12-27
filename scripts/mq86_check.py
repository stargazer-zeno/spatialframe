"""Reconstruct MQ86 physical choices and paired intervals directly from raw logits.

python -B scripts/mq86_check.py MQ16 MQ58 MQ60 MQ61 MQ82 MQ83 MQ85 CAPTURE BLIND RESULTS_JSON NEW_JSON
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq61_score import array
from mq77_inputs import MODELS, seal, load
from mq77_policy import require
from mq83_check import KEYS
from mq83_score import BLIND, targets
from mq84_check import difference, polarity
from mq84_views import PANELS, SIZES
from mq86_decode import HISTORY


def reconstruct(row, prefix):
    """Local scalar implementation with explicit color, slot and photo indices."""
    all_scores = []
    answers = []
    for j in range(1 if prefix == "O" else 2):
        arm = "O" if prefix == "O" else prefix+str(j)
        scores = row["arms"][arm]["scores"]
        margins = []
        for red_slot in (0, 1):
            m = difference(scores[red_slot])
            right_is_blue = red_slot == j
            margins.append(m if right_is_blue else -m)
        answers.append(polarity(sum(margins)/2))
        all_scores.extend(margins)
    return answers, polarity(sum(all_scores)/len(all_scores)), all_scores


def verify_effects(group, diffs, changes):
    labels = sorted(set(group))
    ids = [group == t for t in labels]
    size = np.array([sum(m) for m in ids])
    n = len(size)
    counts = np.zeros((10000, n), int)
    choices = np.random.default_rng(20261227).choice(n, counts.shape)
    np.add.at(counts, (np.arange(len(counts))[:, None], choices), 1)
    require(set(changes) == set(diffs), "contrast list")
    for k, delta in diffs.items():
        z = np.array([sum(delta[m]) for m in ids])
        q = np.percentile(100*(counts @ z)/(counts @ size), (2.5, 97.5))
        r = changes[k]
        np.testing.assert_allclose(q, r["ci"], atol=1e-10, rtol=0)
        require(r["gain"] == sum(max(0, x) for x in delta)
                and r["harm"] == sum(max(0, -x) for x in delta)
                and r["net"] == sum(delta) and r["omit_min"] == min(sum(z)-z), "net")
    return len(diffs)


def audit(meta, previous, blind, records, y, report, ref):
    idx = np.flatnonzero(meta["state"] == 3)
    h = meta["hand"][idx]
    group = meta["group"]
    np.testing.assert_array_equal(idx, [v["i"] for v in records])
    fixed = np.where(np.abs(meta["state"]) == 1, meta["state"], previous["direct"])
    solved = {}
    predictions = {}
    for key in ("O", "G", "C"):
        per_order, final, scores = zip(*(reconstruct(row, key) for row in records))
        np.testing.assert_allclose(scores, blind[key+"_raw"].reshape(len(h), -1), atol=1e-11, rtol=0)
        if key != "O":
            solved[key] = np.asarray(per_order)
            np.testing.assert_array_equal(per_order, blind[key+"_separate"])
        pred = fixed.copy()
        pred[idx] = h*final
        np.testing.assert_array_equal(pred, blind[key])
        predictions[key] = pred
    for k in ("N", "R", "L", "M", "direct"):
        np.testing.assert_array_equal(blind[k], previous[k])
        predictions[k] = previous[k]
    hit = {k: np.equal(v, y).astype(float) for k, v in predictions.items()}
    hit["NR"] = (hit["N"]+hit["R"])/2
    for k, values in hit.items():
        require(report["cells"]["full"]["correct"][k] == sum(values), "hit")
    intervals = verify_effects(group, {"C-"+k: hit["C"]-hit[k] for k in ("G", "O", "M", "NR", "L")},
                               report["changes"])
    masks = {"pairs": np.ones(len(idx), bool)}
    if ref:
        masks.update(matched=ref["ref"][idx] != 0, strict=ref["strict"][idx].astype(bool))
    for label, use in masks.items():
        cell = report["orders"][label]
        goal = y[idx]*(h if label == "pairs" else ref["ref"][idx])
        values = {}
        for k in ("C", "G"):
            x, z = solved[k].T
            a, b = x*goal, z*goal
            v = dict(both=a+b == 2, wrong=a+b == -2, slot=a*b == -1, tie=a*b == 0)
            require(all(cell[k][t] == sum(w[use]) for t, w in v.items()), "order audit")
            values[k] = v
        diff = {t: (values["C"][t].astype(int)-values["G"][t].astype(int))[use]
                for t in ("both", "wrong", "slot")}
        intervals += verify_effects(group[idx][use], diff, cell["changes"])
    slots = []
    for r in records:
        for k in ("D0", "D1"):
            a, b = map(difference, r["arms"][k]["scores"])
            slots.append(polarity((a-b)/2))
    dup = report["duplicate"]
    require([slots.count(v) for v in (-1, 0, 1)] == [dup["first"], dup["tie"], dup["second"]], "duplicate")
    return dict(intervals=intervals, pairs=len(idx), full_decisions=len(y)*len(predictions),
                independent_decisions=4*len(idx), duplicate_controls=len(slots))


def run(base, mid, last, old, prev, archive, history, cap, blind, scores, out):
    results = load(scores)
    seal(blind, results["predictions"])
    seal(archive/"blind", BLIND)
    seal(history/"blind", HISTORY)
    seal(prev/"data/keys", KEYS)
    gold = targets(base, mid, last, old, archive/"blind")
    check = {}
    costs = load(blind/"cost.json")
    for k in MODELS:
        seal(cap/k, costs[k]["seal"])
        raw = read(cap/k/"scores.jsonl")
        for p, n in zip(PANELS, SIZES):
            records = [row for row in raw if row["panel"] == p]
            require(len(records) == n, "coverage")
            ref = array(prev/f"data/keys/{k}_score.npz") if p == "transfer" else None
            old_data = array(history/f"blind/{p}_{k}.npz")
            meta = array(archive/f"blind/{p}.npz")
            new = array(blind/f"{p}_{k}.npz")
            summary = audit(meta, old_data, new, records, gold[p], results["panels"][p][k], ref)
            check[p+"_"+k] = summary
            print(k, p, summary)
    dump(out, dict(panels=check, results=digest(scores)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=11)
    run(*parser.parse_args().paths)
