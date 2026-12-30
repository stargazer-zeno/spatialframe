"""Score frozen view comparisons and same-prompt substitutions on training data.

python -B scripts/mq162_score.py TRAIN16 ROSTER PIN FIT KEY VERIFY OUT
The output contains only aggregates. Verification must precede scoring.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import checked, digest
from mq16_score import arm, pairs
from mq61_score import array
from mq77_inputs import load
from mq77_policy import require, sign
from mq158_score import Interval, SEED, REPS, slices
from mq160_score import labels
from mq161_evidence import MODELS
from mq161_score import opportunity
from mq162_roster import panel
from mq162_fit import frozen
from mq162_kernel import KEYS, EPS


def preview(m, r):
    require(r["n"] == 1072*len(KEYS) and r["actions"] == 609*len(KEYS)
            and 0 <= r["score_error"] < EPS and 0 <= r["dual_error"] < EPS, m)


def swaps(score, ids, donor, pool, truth, backup, interval):
    """Report a fixed permutation and the marginal mean over all nonself donors."""
    other = donor[ids]
    require(len(ids) and np.all(other >= 0) and (ids != other).all()
            and np.all(pool[ids] >= 0) and np.all(pool[ids] == pool[other]), "donor")
    raw = sign(score)
    a = raw[ids]
    b = raw[other]
    target = truth[ids]
    fixed = np.where(a, a, backup)
    changed = np.where(b, b, backup)
    h, g = fixed == target, changed == target
    prob = missing = 0.
    options = 0
    for i, y, fallback in zip(ids, target, backup, strict=True):
        candidates = np.flatnonzero(pool == pool[i])
        vals = raw[candidates[candidates != i]]
        options += len(vals)
        prob += float(np.mean(np.where(vals, vals, fallback) == y))
        missing += float(np.mean(vals == 0))
    drift = abs(score[ids]-score[other])
    return dict(n=len(ids), intact=int(h.sum()), swapped=int(g.sum()),
                sign_changes=int((a != b).sum()), changes=int((fixed != changed).sum()),
                missing=[int((x == 0).sum()) for x in (a, b)],
                mean_abs=float(drift.mean()), max_abs=float(drift.max()),
                options=options, expected_correct=prob, expected_missing=missing,
                intact_minus_swapped=interval.compare(h, g))


def compare(actions, truth, parts, folds, interval):
    require(set(actions) == {"Full", *KEYS}, "arms")
    hit = {k: v == truth for k, v in actions.items()}
    result = {}
    for k, h in hit.items():
        cell = slices(h, parts, folds)
        cell["sides"] = [[int(h[truth == s].sum()), int((truth == s).sum())] for s in (-1, 1)]
        cell["balanced"] = sum(a/b for a, b in cell["sides"])/2
        cell["vs_full"] = interval.compare(h, hit["Full"])
        cell["four2_minus_this"] = interval.compare(hit["IHRV2"], h)
        result[k] = cell
    return result


def score(root, roster, pin, fit, key, verify, out):
    frozen(fit, key, pin)
    d = panel(roster, pin)
    receipt = load(verify)
    require(receipt["verifier"] == digest(Path(__file__).with_name("mq162_verify.py"))
            and receipt["key"] == key and receipt["pin"] == pin, "verification identity")
    for m in MODELS:
        preview(m, receipt["models"][m])
    ids, branch = d["ids"], d["branch"]
    rows = checked(root/"plan", "public.jsonl", "seal.json")
    y = labels(root, np.arange(len(rows)))
    match = pairs(rows, y)
    require(match.shape == (175, 2) and len(rows) == 1072, "diagnostic cohort")
    masks = dict(total=np.ones(len(ids), bool), direct=branch[ids] == "direct")
    intervals = {k: Interval(d["group"][ids[ix]]) for k, ix in masks.items()}
    designs = {}
    for name in ("all_rows", "direct", "strict"):
        a, p = ("local", "sub") if name == "strict" else ("donor", "pool")
        selection = d[a] >= 0
        if name != "all_rows":
            selection &= branch == "direct"
        pos = np.flatnonzero(selection)
        require(np.array_equal(d["group"][pos], d["group"][d[a][pos]]), "clusters")
        designs[name] = pos, d[a], d[p], Interval(d["group"][pos])
    results = {}
    shared = {}
    for j, m in enumerate(MODELS):
        full = d["base"][:, j]
        actions = dict(Full=full, **array(fit/(m+".actions.npz")))
        z = array(fit/(m+".npz"))
        require(set(z) == set(KEYS), "margins")
        strat = {}
        for name, ix in masks.items():
            idx = ids[ix]
            act = {k: v[ix] for k, v in actions.items()}
            strat[name] = compare(act, y[idx], d["part"][idx], d["folds"][idx], intervals[name])
            for k in act:
                shared.setdefault(name, {}).setdefault(k, np.ones(len(idx), bool))
                shared[name][k] &= act[k] != y[idx]
        diag, shuffled = {}, {}
        for k, v in z.items():
            raw = sign(v)
            splits = {}
            for name in ("direct", "single", "geometry", "original"):
                use = branch[ids] == name
                splits[name] = opportunity(full[use], raw[ids[use]], y[ids[use]])
            diag[k] = dict(standalone=arm(raw, y, match), routes=splits)
            shuffled[k] = {}
            for name, (pos, other, pool, ci) in designs.items():
                backup = np.zeros(len(pos), int)
                if name != "all_rows":
                    which = np.searchsorted(ids, pos)
                    require(np.array_equal(ids[which], pos), "target index")
                    backup = full[which]
                shuffled[k][name] = swaps(v, pos, other, pool, y, backup, ci)
        results[m] = dict(**strat, diagnostics=diag, swaps=shuffled)
        print(m, {k: v["correct"] for k, v in strat["direct"].items()})
        print(m, {k: [r["intact"], r["swapped"], round(r["expected_correct"], 3)]
                  for k, pairs_ in shuffled.items() for r in (pairs_["direct"],)})
    joint = {name: {k: int(v.sum()) for k, v in entries.items()} for name, entries in shared.items()}
    obj = dict(roster=pin, fit=key, check=digest(verify), score=digest(Path(__file__)),
               draws=REPS, seed=SEED, models=results, both_wrong=joint)
    with out.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "roster", "pin", "fit", "key", "verify", "out"):
        cli.add_argument(name, type=str if name in ("pin", "key") else Path)
    score(**vars(cli.parse_args()))
