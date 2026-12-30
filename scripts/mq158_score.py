"""Score the MQ158 sealed MirrorQA training replay and Full branch substitutions.

python -B scripts/mq158_score.py MQ16 FULL_INPUTS FIT PIN REPLAY NEW_JSON
Output is aggregate only. Route comparisons reuse already exposed training groups.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq16_fit import require, load, direct
from mq16_score import arm, pairs
from mq158_fit import source, MODELS
from mq158_replay import sealed

PINS = {"mirror.npz": "17d8a206dd1ebecfaaa61daee63ac66ed39435fc5c03faef262aaff983e74c08",
        "routes.json": "f0ca0057a7d1cbc15a234c83168d8395375c518c94e1d52fdc7ba7f872e6e86f"}
SEED, REPS = 20261230, 10000


def components(rows, index, folds):
    """Transitive closure of question, source and image equality, as in MQ16."""
    owner = {}
    groups = list(range(len(rows)))

    def root(i):
        while groups[i] != i:
            groups[i] = groups[groups[i]]
            i = groups[i]
        return i
    for i, (row, tag) in enumerate(zip(rows, index, strict=True)):
        for k in enumerate((row["question"], tag["group"], row["sha"])):
            groups[root(i)] = root(owner.setdefault(k, i))
    group = np.array([root(i) for i in range(len(rows))])
    require(len(set(group)) == len(set(zip(group, folds, strict=True))), "group crosses folds")
    return group


class Interval:
    def __init__(self, group):
        _, self.ix, sizes = np.unique(group, return_inverse=True, return_counts=True)
        self.count = len(sizes)
        rng = np.random.default_rng(SEED)
        self.w = rng.multinomial(self.count, np.ones(self.count)/self.count, REPS).astype(float)
        self.n = self.w @ sizes

    def compare(self, hit, old):
        d = hit.astype(int)-old.astype(int)
        result = self.w @ np.bincount(self.ix, weights=d)/self.n
        return dict(groups=self.count, delta_pp=float(d.mean()*100),
                    ci_pp=np.percentile(100*result, [2.5, 97.5]).tolist(),
                    fixed=int((d == 1).sum()), harmed=int((d == -1).sum()))


def slices(hit, part, folds):
    return dict(n=len(hit), correct=int(hit.sum()),
                by_part={str(k): [int(hit[part == k].sum()), int((part == k).sum())]
                         for k in np.unique(part)},
                by_fold=[int(hit[folds == f].sum()) for f in range(4)])


def route(active, pred, fixed):
    return np.where(active & (pred != 0), pred, fixed)


def read_full(folder, rows, part, folds, truth):
    for name, pin in PINS.items():
        require(digest(folder/name) == pin, "Full version")
    with np.load(folder/"mirror.npz", allow_pickle=False) as z:
        ids, base, groups = z["ids"], z["Full"], z["group"]
        require(len(ids) == len(set(ids)) == 609 and len(set(groups)) == 484, "Full cohort")
        require(min(ids) >= 0 and max(ids) < len(rows), "training indices")
        require(len(set(zip(groups, folds[ids]))) == 484, "Full cross-fold issue")
        np.testing.assert_array_equal(part[ids], z["part"])
        np.testing.assert_array_equal(z["sha"], [rows[i]["sha"] for i in ids])
        active = np.array([r["kind"] == "original" for r in load(folder/"routes.json")])
        require(active.shape == (609,) and active.sum() == 223, "visual branch")
        np.testing.assert_array_equal(base[active], z["X"][active])
        np.testing.assert_array_equal((base == truth[ids, None]).sum(0), [483, 488, 476])
    return ids, base, groups, active


def score(root, full, fit, pin, replay, out):
    meta = sealed(fit, pin)
    check = load(replay)
    require(check["fit"] == pin and check["verifier"] == digest(Path(__file__).with_name("mq158_replay.py"))
            and all(check["models"][key]["identical_decisions"] == 18*1072 for key in MODELS),
            "verify decisions first")
    rows, idx, y, folds, archive, _ = source(root)
    part = np.array([j["part"] for j in idx])
    group = components(rows, idx, folds)
    paired = pairs(rows, y)
    require(len(paired) == 175, "matched cohort")
    ids, base, subgroups, active = read_full(full, rows, part, folds, y)
    original, sub = Interval(group), Interval(subgroups)
    routed = {}
    other = np.isin(part, ["ear", "eye"])
    both = {}
    summary = dict(fit=pin, full_sources=PINS, inputs=meta["inputs"], models={}, seed=SEED,
                   bootstrap_draws=REPS, groups=original.count, pairs=len(paired),
                   route_rows=int(active.sum()), n=len(y), body_parts=6, full_rows=len(ids))
    for j, (m, name) in enumerate(MODELS.items()):
        ref = base[:, j] == y[ids]
        with np.load(fit/(m+".npz"), allow_pickle=False) as z:
            scores = dict(z)
        native = direct(archive[name][1])
        scores.update(letter=native["native"], order_mean=native["ensemble"])
        hit = {k: np.sign(a) == y for k, a in scores.items()}
        record = {}
        for k, a in scores.items():
            sign = np.sign(a)
            require(sign.shape == y.shape and np.isfinite(sign).all(), "response")
            fixed = route(active, sign[ids], base[:, j])
            ok = fixed == y[ids]
            routed.setdefault(k, []).append(ok)
            views = 1 if k in ("native", "letter") else 2 if k in ("mirror", "order_mean") else 4
            item = arm(sign, y, paired)
            item.update(slices(hit[k], part, folds))
            item.update(views=views, ear_eye=int(hit[k][other].sum()),
                        hand_foot_leg=int(hit[k][np.isin(part, ["hand", "foot", "leg"])].sum()),
                        direct609=slices(hit[k][ids], part[ids], folds[ids]),
                        reviewed609=slices(ok, part[ids], folds[ids]),
                        vs_full=sub.compare(ok, ref),
                        extra_views_upper=int(active.sum())*views)
            record[k] = item
        comparisons = {}
        for k, controls in (("body", ["native", "mirror", "multi2", "split2", "P", "projected",
                                      "axis_X", "axis_Y", "no_EP", "no_XY"]),
                            ("P", ["native", "mirror", "X", "multi2"])):
            for control in controls:
                comparisons[k+"-"+control] = original.compare(hit[k], hit[control])
        summary["models"][m] = dict(heads=record, vs=comparisons,
                                    full=slices(ref, part[ids], folds[ids]),
                                    full_original=int(ref[active].sum()))
        print(m, "counts: all / contrast / hand foot leg / Full substitution")
        for k, v in record.items():
            print(k, v["correct"], v["both"], v["hand_foot_leg"], v["reviewed609"]["correct"])
    old = (base[:, :2] != y[ids, None]).all(1)
    for k, q in routed.items():
        lost = ~np.any(q, axis=0)
        both[k] = dict(missed=int(lost.sum()), fixed=int((old & ~lost).sum()),
                       new=int((~old & lost).sum()))
    summary.update(both_wrong_full=int(old.sum()), both_wrong=both)
    dump(out, summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "full", "fit", "pin", "replay", "out"):
        ap.add_argument(arg, type=str if arg == "pin" else Path)
    score(**vars(ap.parse_args()))
