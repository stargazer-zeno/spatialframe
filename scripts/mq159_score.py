"""Score MQ159 after the independent nested replay, on training records only.

python -B scripts/mq159_score.py TRAIN16 FULL_INPUTS COLOR_INPUTS FIT158 PIN158 FIT PIN REPLAY OUT
Saves compact aggregates. The seal, decisions and feature sources are immutable.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import digest
from mq16_fit import load, require
from mq158_fit import MODELS
from mq158_score import Interval, SEED, REPS
from mq159_data import inputs, HEADS
from mq159_gate import POLICIES
from mq159_replay import verified


def ranking(scores, folds, eligible, primary):
    """Choose without outcomes. One deterministic shared tie order per cohort."""
    require(not (primary & ~eligible).any(), "primary outside pool")
    rng = np.random.default_rng(SEED)
    ties = rng.permutation(len(eligible))
    require(all(len(x) == len(eligible) and np.isfinite(x).all() for x in scores.values()),
            "invalid rank input")
    policies = {}
    for budget in (25, 50, 75, "matched"):
        takes = {k: np.zeros_like(eligible) for k in scores}
        prob = np.zeros(len(eligible))
        counts = []
        for fold in range(4):
            ix = np.flatnonzero(eligible & (folds == fold))
            k = int(primary[ix].sum()) if budget == "matched" else len(ix)*budget//100
            counts.append(k)
            if not len(ix):
                continue
            prob[ix] = k/len(ix)
            for name, s in scores.items():
                rank = np.lexsort((ties[ix], -s[ix]))
                takes[name][ix[rank[:k]]] = True
        require(all(int(a.sum()) == sum(counts) and not (a & ~eligible).any() for a in takes.values()),
                "ranking coverage")
        policies[str(budget)] = (takes, prob, counts)
    np.testing.assert_array_equal(policies["matched"][0]["body"], primary)
    return policies


def auc(scores, folds, pool, gain):
    wins, n = 0., 0
    for fold in range(4):
        current = pool & (folds == fold)
        d = scores[current & (gain == 1), None] - scores[current & (gain == -1)][None, :]
        wins += float((d > 0).sum()) + .5*int((d == 0).sum())
        n += d.size
    return dict(pairs=n, concordant=wins, fraction=wins/n if n else None)


def differences(new, old, ix):
    d = new[ix].astype(int)-old[ix].astype(int)
    return dict(n=len(d), correct=int(new[ix].sum()), fixed=int((d > 0).sum()),
                harmed=int((d < 0).sum()), net=int(d.sum()))


def evaluate(model, fit, folds, active, old, colors, margins):
    """Read only sealed outputs, no answer lookup before ranking and policy choice."""
    f = folds[active]
    val = np.full((len(f), len(POLICIES)), np.nan)
    edits = np.zeros_like(val, dtype=bool)
    records = []
    for fold in range(4):
        with np.load(fit/f"{model}.{fold}.npz") as z:
            val[f == fold] = z["estimates"]
            edits[f == fold] = z["action"]
        rec = load(fit/f"{model}.{fold}.json")
        records.append(dict(n=rec["n"], fixes=rec["fixes"],
                            weights={k: v["weight"] for k, v in rec["states"].items()}))
    require(np.isfinite(val).all(), "missing gate output")
    prop, support = (margins[:, HEADS.index(k)] for k in ("multi2", "body"))
    offer = old.copy()
    offer[active] = np.sign(prop)
    pool = active & (offer != 0) & (offer != old)
    require(pool.sum() == 73 and np.all(abs(old[active]) == 1), "proposal mismatch")
    body_vote = np.zeros_like(old)
    body_vote[active] = np.sign(support)
    choose = {"Full": np.zeros_like(active), "all": pool, "agree": pool & (body_vote == offer)}
    ranks = {}
    for i, name in enumerate(POLICIES):
        take = np.zeros_like(active)
        take[active] = edits[:, i]
        score = np.zeros(len(old))
        score[active] = val[:, i]
        np.testing.assert_array_equal(take, pool & (score > 0))
        choose[name] = take
        ranks[name] = score
    for name, score in (("rank_B", abs(prop)), ("weak_A", -abs(colors.mean(1))),
                        ("raw_body", np.sign(prop)*support)):
        ranks[name] = np.zeros(len(old))
        ranks[name][active] = score
    budgets = ranking(ranks, folds, pool, choose["body"])
    return choose, offer, pool, ranks, budgets, records


def report_one(outcome, old, truth, groups, folds, part, active, ci):
    choose, offer, pool, ranks, budgets, records = outcome
    correct = {k: np.where(v, offer, old) == truth for k, v in choose.items()}
    before = correct["Full"]
    gain = (offer == truth).astype(int)-before.astype(int)
    require(np.all(abs(gain[pool]) == 1), "not binary")
    slices = dict(branch=active, conflict=pool, **{k: part == k for k in ("hand", "foot", "leg")})
    comparisons = dict(total=ci, **{k: Interval(groups[s]) for k, s in slices.items()})
    slices["total"] = np.ones_like(pool)
    results = {}
    for k, hit in correct.items():
        require(np.array_equal(hit != before, choose[k]), "neutral override")
        item = differences(hit, before, slices["total"])
        item["switched"] = int(choose[k].sum())
        item["by_fold"] = [differences(hit, before, folds == f) for f in range(4)]
        item["slices"] = {name: differences(hit, before, mask) for name, mask in slices.items()
                          if name != "total"}
        item["vs_full"] = ci.compare(hit, before)
        item["body_minus"] = ci.compare(correct["body"], hit)
        if k in ("Full", "confidence", "magnitude", "axis_X", "split2", "native", "agree"):
            item["body_minus_by_slice"] = {
                name: comparisons[name].compare(correct["body"][s], hit[s])
                for name, s in slices.items() if name != "total"}
        results[k] = item
    order = {}
    for tag, (masks, prob, count) in budgets.items():
        order[tag] = dict(quota=count, random_net=float(prob @ gain),
                          net={k: int(gain[m].sum()) for k, m in masks.items()},
                          exchanged={k: int((m & ~masks["body"]).sum()) for k, m in masks.items()})
    return dict(methods=results, folds=records, budgets=order,
                ranking={k: auc(v, folds, pool, gain) for k, v in ranks.items()},
                conflicts=[int((pool & (folds == f)).sum()) for f in range(4)],
                fixable=int((gain[pool] > 0).sum()), risk=int((gain[pool] < 0).sum())), correct


def score(root, full, colors, prior, pin, fit, key, replay, out):
    meta = verified(fit, key, pin)
    check = load(replay)
    require(check["verifier"] == digest(Path(__file__).with_name("mq159_replay.py"))
            and check["fit"] == key and all(check["models"][m]["actions"] == len(POLICIES)*223
            and check["models"][m]["inner_signs"] == 804*4*len(HEADS)
            and check["models"][m]["flipped_outer_checks"] == 4 for m in MODELS), "replay required")
    y, f, _, cohort, pairs, margins, _ = inputs(root, full, colors, prior, pin)
    ix, active, groups, base = (cohort[k] for k in ("ids", "active", "groups", "base"))
    folds = f[ix]
    outcomes = [evaluate(m, fit, folds, active, base[:, j], pairs[m], margins[m])
                for j, m in enumerate(MODELS)]
    truth = y[ix]
    np.testing.assert_array_equal((base == truth[:, None]).sum(0), [483, 488])
    summary = dict(fit=key, source=pin, models={}, seed=SEED, draws=REPS, groups=len(set(groups)),
                   cost=dict(full=574, extra_upper=4*len(ix[active])),
                   revisions={m: x["revision"] for m, x in meta["models"].items()})
    ci = Interval(groups)
    hits = {}
    for j, m in enumerate(MODELS):
        result, hit = report_one(outcomes[j], base[:, j], truth, groups, folds, cohort["part"], active, ci)
        summary["models"][m] = result
        hits[m] = hit
        require(tuple(int(hit[k].sum()) for k in ("all", "agree")) == ((476, 495), (491, 494))[j],
                "MQ158 reference")
        print(m, "scores", {k: z["correct"] for k, z in result["methods"].items()})
    common = {k: ~hits["q4"][k] & ~hits["q8"][k] for k in hits["q4"]}
    summary["both_wrong"] = {k: dict(n=int(c.sum()), fixed=int((common["Full"] & ~c).sum()),
                                      new=int((c & ~common["Full"]).sum())) for k, c in common.items()}
    with out.open("x", encoding="utf-8") as handle:
        # Keep the detailed slice comparisons compact but stable and machine readable.
        json.dump(summary, handle, sort_keys=True, allow_nan=False, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "full", "colors", "prior", "pin", "fit", "key", "replay", "out"):
        parser.add_argument(field, type=str if field in ("key", "pin") else Path)
    score(**vars(parser.parse_args()))
