"""Score MQ138 only after the complete schedule, costs and three-model votes are sealed.

python -B scripts/mq138_score.py MQ16 RUN PIN NEW_JSON
Print training results and publish aggregate counts, intervals and multiplicity checks.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from mq8_data import digest
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq101_audit import answers, SEED, REPS
from mq132_score import pairs
from mq132_stats import events
from mq133_stats import bounds, by_prompt
from mq136_score import sensitivity
import mq138_lock as lock

same = np.testing.assert_array_equal
OTHERS = tuple(k for k in lock.ARMS if k != "Full")


def sealed(root, pin):
    meta = seal(root/"blind", pin)
    require(meta["code"] == digest(Path(lock.__file__)) and meta["source"] == lock.BASE
            and meta["original"] == lock.REF and meta["table"] == lock.TABLE, "prediction version")
    d, rows = lock.selected(root, meta["selected"])
    votes = array(root/"blind/votes.npz")
    same(votes.pop("ids"), d["ids"])
    require(tuple(votes) == lock.ARMS, "policy order")
    for k, v in votes.items():
        require(v.shape == (609, 3) and np.isin(v, (-1, 0, 1)).all(), "response type")
        free = np.array([r["kind"] not in lock.PAID for r in rows[k]])
        expected = np.asarray([r["vote"] for r in rows[k]])[free]
        same(v[free], np.repeat(expected[:, None], 3, axis=1))
    return d, rows, votes


def exact(delta, groups):
    """Exact two-sided tail from independent sign swaps of nonzero group sums."""
    require(len(delta) == len(groups) and np.isin(delta, (-1, 0, 1)).all(), "paired change")
    _, inv = np.unique(groups, return_inverse=True)
    vals = np.bincount(inv, weights=delta).astype(int)
    mass = {0: 1}
    for w in vals[vals != 0]:
        nxt = Counter()
        for x, count in mass.items():
            nxt[x+int(w)] += count
            nxt[x-int(w)] += count
        mass = nxt
    total = 2**int(np.count_nonzero(vals))
    require(sum(mass.values()) == total, "sign mass")
    return sum(v for k, v in mass.items() if abs(k) >= abs(int(delta.sum())))/total


def holm(p):
    p = np.asarray(p, float)
    require(p.ndim == 1 and ((p >= 0) & (p <= 1)).all(), "probabilities")
    idx = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[idx] = np.minimum(1., np.maximum.accumulate(p[idx]*np.arange(len(p), 0, -1)))
    return adjusted


def adjust(table):
    for keys in (["M"], [k for k in OTHERS if k != "M"]):
        raw = [p for k in keys for p in table[k]["p"]]
        corrected = holm(raw).reshape(-1, 3)
        for k, values in zip(keys, corrected, strict=True):
            table[k]["holm"] = values.tolist()


def panel(hit, groups, prompt=None, tests=False):
    scores = {k: dict(correct=v.sum(0).tolist(), none=int((~v.any(1)).sum()), all=int(v.all(1).sum()))
              for k, v in hit.items()}
    result = dict(n=len(groups), groups=len(set(groups)), scores=scores, versus={})
    base = hit["Full"]
    delta = np.stack([base.astype(int)-hit[k] for k in OTHERS], axis=1)
    intervals = bounds(delta, groups)
    if prompt is not None:
        balanced, ids = by_prompt(delta, prompt, groups)
        weighted = bounds(balanced, ids)
        result["prompts"] = len(ids)
    shared = np.column_stack([base.any(1).astype(int)-hit[k].any(1) for k in OTHERS])
    common = bounds(shared[:, :, None], groups)
    for j, k in enumerate(OTHERS):
        change = delta[:, j]
        r = dict(net=change.sum(0).tolist(), pp=(100*change.mean(0)).round(4).tolist(),
                 ci95=intervals[j] if intervals else None, gain=(change > 0).sum(0).tolist(),
                 harm=(change < 0).sum(0).tolist(), fixed_misses=int((shared[:, j] > 0).sum()),
                 new_misses=int((shared[:, j] < 0).sum()), miss_reduction_ci95=common[j][0] if common else None)
        if prompt is not None:
            r.update(prompt_pp=(100*balanced[:, j].mean(0)).round(4).tolist(),
                     prompt_ci95=weighted[j] if weighted else None, drop_group_range=sensitivity(change, groups))
        if tests:
            r["p"] = [exact(x, groups) for x in change.T]
        result["versus"][k] = r
    if tests:
        adjust(result["versus"])
    return result


def singles(pred, y, g, prompt, tests):
    hit = {k: v == y[:, None] for k, v in pred.items()}
    result = panel(hit, g, prompt, tests)
    require(set(y) == {-1, 1}, "two target sides")
    result["left_right"] = [int((y == s).sum()) for s in (-1, 1)]
    for k, v in pred.items():
        rate = np.stack([hit[k][y == s].mean(0) for s in (-1, 1)])
        result["scores"][k].update(unanswered=(v == 0).sum(0).tolist(),
            macro=(100*rate.mean(0)).round(4).tolist(), explicit_wrong=int((v == -y[:, None]).all(1).sum()))
        if k != "Full":
            result["versus"][k].update(tie_rescued=((v == 0) & hit["Full"]).sum(0).tolist(),
                                       tie_harm=((pred["Full"] == 0) & hit[k]).sum(0).tolist())
    return result


def paired(pred, fixed, d):
    a, b = fixed.T
    for k in ("prompt", "group", "part"):
        same(d[k][a], d[k][b])
    require((d["source"][a] != d["source"][b]).all(), "same provenance")
    outcomes = {k: events(v, fixed) for k, v in pred.items()}
    result = panel({k: r["both"] for k, r in outcomes.items()}, d["group"][a])
    for k, r in outcomes.items():
        result["scores"][k].update({key: v.sum(0).tolist() for key, v in r.items() if key != "both"})
    return result


def main(source, root, pin, out):
    d, routes, pred = sealed(root, pin)
    y, photos = answers(source, d["ids"])
    require(photos == set(d["sha"]) and len(photos) == 609 and np.isin(y, [-1, 1]).all(), "train")
    masks = lock.sel.subset(d)
    fixed, _ = pairs(d, y, masks["all"])
    require(len(fixed) == 34 and len(np.unique(fixed)) == 68, "fixed edges")
    result = dict(models=["q4", "q8", "iv"], seed=SEED, reps=REPS, single={}, fixed=paired(pred, fixed, d))
    for k, m in masks.items():
        result["single"][k] = singles({key: v[m] for key, v in pred.items()}, y[m],
                                     d["group"][m], d["prompt"][m], k == "all")
    full = result["single"]["all"]
    for k, expected in (("D", [373,349,316]), ("L", [430,425,408]), ("X", [430,425,414]),
                        ("M", [473,480,468])):
        same(full["scores"][k]["correct"], expected)
    changes = {}
    for name in lock.sel.policy.NEW:
        m = np.array([r["kind"] == name for r in routes["Full"]])
        changes[name] = dict(n=int(m.sum()), groups=len(set(d["group"][m])),
            baseline=(pred["M"][m] == y[m, None]).sum(0).tolist(),
            after=(pred["Full"][m] == y[m, None]).sum(0).tolist(),
            changed=(pred["Full"][m] != pred["M"][m]).sum(0).tolist(),
            pairs=int(m[fixed].any(1).sum()))
    result["interventions"] = changes
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(out.resolve())
    for k, value in result["single"].items():
        print(k, value["n"], {name: rec["correct"] for name, rec in value["scores"].items()})
    print(full["versus"]["M"])
    print("pairs", result["fixed"]["scores"]["Full"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "root", "pin", "out"):
        cli.add_argument(k, type=str if k == "pin" else Path)
    main(**vars(cli.parse_args()))
