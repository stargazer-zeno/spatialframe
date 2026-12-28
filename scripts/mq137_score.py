"""Score locked MQ137 votes on the MQ16 training whitelist and fixed pairs only.

python -B scripts/mq137_score.py MQ16 MQ132 MQ134 MQ136 RUN PIN NEW_JSON
Aggregate paired changes by question, prompt and historical connected group.
"""
import argparse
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
import mq137_lock as lock
from mq137_select import scopes
from mq136_score import sensitivity

same = np.testing.assert_array_equal
CONTRASTS = ("S-E", "A-E", "C-E", "A-S", "C-A", "C-S")


def sealed(prior, base, last, root, pin):
    meta = seal(root/"blind", pin)
    require(meta["code"] == digest(Path(lock.__file__)) and meta["prior"] == lock.LAST, "lock version")
    d, z, t, old, bills = lock.inputs(prior, base, last, root, meta["selected"])
    pred = array(root/"blind/votes.npz")
    same(pred.pop("ids"), d["ids"])
    require(tuple(pred) == lock.ARMS, "method set")
    votes, costs = lock.replay(d, z, t, old, bills)
    charged = array(root/"blind/costs.npz")
    for k in votes:
        same(votes[k], pred[k])
        same(costs[k], charged[k])
    return d, z, t, pred


def metrics(hit, groups, prompts=None, repeated=None, detailed=True):
    total = len(groups)
    result = dict(n=total, groups=len(set(groups)))
    if not total:
        return result
    cube = np.stack(list(hit.values()), axis=1).astype(int)
    keys = tuple(hit)
    require(cube.shape == (total, len(keys), 2) and np.isin(cube, (0, 1)).all(), "binary panel")
    result["scores"] = {}
    for j, k in enumerate(keys):
        row = dict(correct=cube[:, j].sum(0).tolist(), both_wrong=int((cube[:, j].sum(1) == 0).sum()))
        if repeated is not None:
            row["repeated"] = repeated[k].sum(0).tolist()
        result["scores"][k] = row
    if not detailed:
        return result
    comparisons = [tuple(keys.index(k) for k in key.split("-")) for key in CONTRASTS]
    diff = np.stack([cube[:, i]-cube[:, j] for i, j in comparisons], axis=1)
    limits = bounds(diff, groups)
    if prompts is not None:
        balanced, cluster = by_prompt(diff, prompts, groups)
        robust = bounds(balanced, cluster)
        result["prompts"] = len(balanced)
    result["comparisons"] = {}
    for t, (i, j) in enumerate(comparisons):
        u = diff[:, t]
        before, after = [cube[:, s].sum(1) == 0 for s in (j, i)]
        row = dict(gain=(u > 0).sum(0).tolist(), harm=(u < 0).sum(0).tolist(),
                   net=u.sum(0).tolist(), pp=(100*u.mean(0)).round(4).tolist(),
                   ci95=limits[t] if limits else None, drop_group_range=sensitivity(u, groups),
                   recovered=int((before & ~after).sum()), introduced=int((after & ~before).sum()))
        if prompts is not None:
            row.update(prompt_pp=(100*balanced[:, t].mean(0)).round(4).tolist(),
                       prompt_ci95=robust[t] if robust else None)
        result["comparisons"][CONTRASTS[t]] = row
    return result


def alternatives(side, y, errors):
    """Coverage of the candidate set only. No decisions are made from this table."""
    require(side.ndim == 2 and len(side) == len(y) == len(errors)
            and np.isin(side, [-1, 0, 1]).all() and np.isin(y, [-1, 1]).all(), "outputs")
    ok = (side == y[:, None]).any(1)
    bad = (side == -y[:, None]).any(1)
    def counts(m):
        return dict(n=int(m.sum()), only_correct=int((m & ok & ~bad).sum()),
                    only_wrong=int((m & ~ok & bad).sum()), both=int((m & ok & bad).sum()),
                    empty=int((m & ~ok & ~bad).sum()))
    return dict(all=counts(np.ones(len(y), bool)), both_wrong_E=counts(errors))


def main(source, prior, base, last, root, pin, out):
    d, z, t, pred = sealed(prior, base, last, root, pin)
    y, photos = answers(source, d["ids"])
    require(set(d["sha"]) == photos and len(photos) == 609 and np.isin(y, [-1, 1]).all(), "train cohort")
    hit = {k: a == y[:, None] for k, a in pred.items()}
    masks = scopes(z, t)
    primary = ("all", "direction", "rejected", "live", "single", "multi", "largest_only")
    single = {k: metrics({a: v[m] for a, v in hit.items()}, d["group"][m], d["prompt"][m],
                         detailed=k in primary) for k, m in masks.items()}
    evidence = {k: alternatives(t["side"][m], y[m], ~hit["E"][m].any(1))
                for k, m in masks.items() if k in ("live", "single", "multi")}
    fixed, _ = pairs(d, y, masks["all"])
    require(len(fixed) == 34 and len(np.unique(fixed)) == 68, "pairs")
    values = {k: events(v, fixed) for k, v in pred.items()}
    paired = metrics({k: v["both"] for k, v in values.items()}, d["group"][fixed[:, 0]],
                     repeated={k: v["repeated"] for k, v in values.items()})
    paired["coverage"] = {k: int(masks[k][fixed].any(1).sum()) for k in
                          ("live", "multi", "single", "support_S", "support_A", "support_C")}
    same(single["all"]["scores"]["E"]["correct"], [478, 484])
    same(single["direction"]["scores"]["E"]["correct"], [34, 42])
    same(paired["scores"]["E"]["correct"], [29, 24])
    result = dict(models=["q4", "q8"], seed=SEED, reps=REPS, single=single, fixed=paired, evidence=evidence)
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(out.resolve())
    for k in primary:
        print(k, single[k]["n"], single[k]["scores"])
    print(evidence["multi"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "prior", "base", "last", "root", "pin", "out"):
        cli.add_argument(k, type=str if k == "pin" else Path)
    main(**vars(cli.parse_args()))
