"""Score MQ19 sealed readouts, check against MQ16 and audit paired errors.

Usage: python -B scripts/mq19_score.py MQ16 FIT NEW.json.
Outputs training-only aggregate metrics, prompt-cluster intervals and gate.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq16_fit import load, require, verify
from mq16_features import MODES, SEED, REVISIONS
from mq16_score import arm, pairs, Cluster, DRAWS
from mq19_fit import ARMS
from mq19_pairs import (combinations, groups_for, count, cross, metrics,
                        sensitivity)


def validate(folder, base):
    meta = load(folder / "seal.json")
    require(meta["code"] == digest(Path(__file__).with_name("mq19_fit.py"))
            and meta["seed"] == SEED and meta["plan"] == digest(base / "plan/seal.json"),
            "training identity")
    expected = {f"{model}.{role}.npz" for model in REVISIONS for role in ("weights","scores")}
    require(set(meta["files"]) == expected, "missing archive")
    for model in REVISIONS:
        require(meta["sources"][model] == digest(base/model/"seal.json"), "source drift")
    for name, value in meta["files"].items():
        require(digest(folder / name) == value, "score or weight drift")
    return meta


def replay(folder, model, h, folds):
    with np.load(folder / f"{model}.scores.npz", allow_pickle=False) as z:
        scores = dict(z)
    require(set(scores) == set(ARMS), "arm coverage")
    with np.load(folder / f"{model}.weights.npz", allow_pickle=False) as z:
        require(set(z.files) == {f"{k}_{name}" for k in range(4) for name in ARMS}, "weights")
        for col, mode in enumerate(["native", "swap"]):
            view = h[MODES.index(mode), :, -1].astype(float)
            for k in range(4):
                use = folds == k
                for name in ARMS:
                    v = z[f"{k}_{name}"]
                    got = view[use] @ v[:-1] + v[-1]
                    require(np.allclose(scores[name][use, col], got, rtol=0, atol=1e-9),
                            "out-of-fold replay")
    return scores


def summary(score, rows, y, parts, ix):
    ok = (score * y[:, None] > 0).all(1)
    hits = ok[ix].all(1)
    per = {}
    for key, sel in groups_for(parts):
        sub = ix[sel[ix[:, 0]]]
        per[key] = dict(questions=count(sel), dual_hits=count(ok[sel]), **metrics(score, sub))
    macro = sensitivity(score, combinations(rows,y,np.ones(len(y),bool)))
    result = dict(groups=per, all_matches=macro,
                  original=arm(np.sign(score[:,0]), y, ix),
                  swapped=arm(np.sign(score[:,1]), y, ix))
    return result, ok, hits


def shared(v1, v2, y, ix):
    """Describe image-level co-errors separately from four-decision successes."""
    a, b = [s[ix] * y[ix, None] for s in (v1, v2)]
    wrong1, wrong2 = (a < 0).all(2), (b < 0).all(2)
    same = wrong1 & wrong2
    change1, change2 = [(np.sign(z[:,:,0]) != np.sign(z[:,:,1])) for z in (a,b)]
    return dict(images=int(ix.size), both_wrong_twice=count(same),
                pairs_with_common_miss=count(same.any(1)), common_wrong_left=count(same[:,0]),
                decisions_wrong_both=count((a < 0) & (b < 0)),
                two_wrong=cross(wrong1,wrong2), changed=cross(change1, change2),
                four=cross((a > 0).all((1,2)),(b > 0).all((1,2))))


def gate(results, comparison):
    groups = {k: v["groups"] for k,v in results.items()}
    c, base = groups["center"], groups["dual"]
    primary = comparison["dual"]["paired"]
    return dict(gain=primary["delta_pp"] >= 3, interval=primary["ci_pp"][0] > 0,
                above_controls=all(c["all"]["four"] > groups[a]["all"]["four"]
                                   for a in ("weight","gap","shuffle")),
                no_limb_loss=c["limbs"]["four"] >= base["limbs"]["four"],
                no_hand_loss=c["hand"]["four"] >= base["hand"]["four"],
                no_total_loss=c["all"]["dual_hits"] >= base["all"]["dual_hits"])


def scoring(base, folder):
    meta = validate(folder, base)
    rows, idx, y, folds, archives, _ = verify(base)
    parts = np.array([r['part'] for r in idx])
    ix = pairs(rows, y)
    hand = ix[parts[ix[:,0]] == "hand"]
    ref = load(Path("reports/mq16_body/order.json"))["models"]
    previous = load(Path("reports/mq19_pairs/pairs.json"))
    questions = np.array([r["question"] for r in rows])
    full, paired = Cluster(questions), Cluster(questions[ix[:,0]])
    by_model, values = {}, {}
    for model, (h, *_) in archives.items():
        scores = values[model] = replay(folder, model, h, folds)
        reports, ok, hits = {}, {}, {}
        for name, v in scores.items():
            reports[name], ok[name], hits[name] = summary(v, rows, y, parts, ix)
        orig, known = reports["dual"], ref[model]["arms"]["both"]
        require(all(orig[k] == known[k] for k in ("original","swapped"))
                and orig["groups"]["all"]["dual_hits"] == known["both_orders"],
                "baseline drift")
        for k, sel in groups_for(parts):
            require(metrics(scores["dual"], ix[sel[ix[:,0]]]) ==
                    previous["models"][model]["dual"][k], "paired status drift")
        cmp = {}
        for name in ARMS:
            if name == "center":
                continue
            cmp[name] = dict(paired=paired.diff(hits["center"], hits[name]),
                             questions=full.diff(ok["center"], ok[name]))
        checks = gate(reports, cmp)
        by_model[model] = dict(arms=reports, center_vs=cmp, checks=checks, passes=all(checks.values()),
                               matching=[{k: v[k] for k in ("n","k","retained")}
                                         for v in meta["fits"][model]])
    names = previous['model_order']
    common = {k: shared(*(values[m][k] for m in names), y, hand) for k in ARMS}
    require(common['dual']['four'] == previous['overlap']['four'], "model intersection")
    return dict(seed=SEED, draws=DRAWS, models=by_model,
                gate=all(v["passes"] for v in by_model.values()),
                hand_overlap=common, model_order=names, code=digest(Path(__file__)),
                training=meta["code"], features=meta["sources"], plan=meta["plan"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "fit", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = scoring(args.base, args.fit)
    dump(args.out, result)
    print(args.out, "gate", result["gate"])
    for model, r in result["models"].items():
        print(model, {k: v['groups']['all']['four'] for k,v in r['arms'].items()})
