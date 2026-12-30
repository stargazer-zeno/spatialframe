"""Match the number of MQ158 multi2 overrides within fold and body part.

python -B scripts/mq158_matched.py MQ16 FULL_INPUTS FIT PIN AGREEMENT NEW_JSON
Post-hoc diagnostic on prior out-of-fold scores. No selection on labels.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import dump
from mq16_fit import load, require
from mq158_fit import source, MODELS
from mq158_replay import sealed
from mq158_score import components, read_full, Interval


CONTROLS = ("native", "mirror", "split2", "axis_X", "P")


def allocate(active, old, scores, fold, part):
    """Return equally sized sets, and the marginal selection probability under random review."""
    offer = np.sign(scores["multi2"])
    pool = active & (offer != 0) & (old != offer)
    ref = pool & (np.sign(scores["body"]) == offer)
    ranks = {"confidence": np.abs(scores["multi2"])}
    ranks.update({k: scores[k]*offer for k in CONTROLS})
    masks = {k: np.zeros_like(pool) for k in ranks}
    probability = np.zeros(len(pool), dtype=float)
    cells = []
    for f, p in sorted(set(zip(fold[pool], part[pool], strict=True))):
        ids = np.flatnonzero(pool & (fold == f) & (part == p))
        k = int(ref[ids].sum())
        probability[ids] = k/len(ids)
        cells.append(dict(fold=int(f), part=str(p), size=len(ids), quota=k))
        for name, value in ranks.items():
            require(np.isfinite(value[ids]).all(), "invalid score")
            top = np.argsort(-value[ids], kind="stable")[:k]
            masks[name][ids[top]] = True
            require(int(masks[name][ids].sum()) == k, "quota mismatch")
    return offer, {"agreement": ref, **masks}, probability, cells


def main(root, full, fit, pin, agreement, out):
    sealed(fit, pin)
    prev = load(agreement)
    require(prev["fit"] == pin and prev["post_hoc"], "agreement provenance")
    target = prev["comparisons"]["body+multi2"]
    rows, idx, y, folds, _, _ = source(root)
    part = np.array([j["part"] for j in idx])
    ids, base, groups, active = read_full(full, rows, part, folds, y)
    comp = components(rows, idx, folds)[ids]
    require(len(set(zip(comp, groups))) == len(set(comp)) == len(set(groups)), "group partition")
    ci = Interval(groups)
    summary = dict(fit=pin, post_hoc=True, models={}, n=len(ids), both_wrong={})
    hit = {}
    for j, model in enumerate(MODELS):
        old = base[:, j]
        with np.load(fit/(model+".npz"), allow_pickle=False) as z:
            scores = {k: z[k][ids] for k in ("body", "multi2", *CONTROLS)}
        offer, masks, prob, cells = allocate(active, old, scores, folds[ids], part[ids])
        truth = y[ids]
        before = old == truth
        gain = (offer == truth).astype(int)-before.astype(int)
        ref = masks["agreement"]
        ref_hit = np.where(ref, offer, old) == truth
        require(int(ref.sum()) == target[model]["switched"]
                and int(ref_hit.sum()) == target[model]["correct"], "review mismatch")
        report = dict(cells=cells, pool=sum(c["size"] for c in cells), k=int(ref.sum()),
                      variable_cells=sum(0 < c["quota"] < c["size"] for c in cells),
                      compulsory=int((prob == 1).sum()), base=int(before.sum()),
                      random_expected_net=float(prob @ gain), methods={})
        for k, mask in masks.items():
            correct = np.where(mask, offer, old) == truth
            hit.setdefault(k, []).append(correct)
            report["methods"][k] = dict(correct=int(correct.sum()), net=int(gain[mask].sum()),
                                        fixed=int((correct & ~before).sum()),
                                        harmed=int((~correct & before).sum()),
                                        only_agreement=int((ref & ~mask).sum()),
                                        only_control=int((mask & ~ref).sum()),
                                        agreement_minus_method=ci.compare(ref_hit, correct))
        summary["models"][model] = report
        print(model, report["pool"], report["k"], report["random_expected_net"],
              {k: v["net"] for k, v in report["methods"].items()})
    for k, val in hit.items():
        summary["both_wrong"][k] = int((~np.any(val, axis=0)).sum())
    dump(out, summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "full", "fit", "pin", "agreement", "out"):
        ap.add_argument(arg, type=str if arg == "pin" else Path)
    main(**vars(ap.parse_args()))
